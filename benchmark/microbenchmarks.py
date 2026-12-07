"""Latency of PolicyEngine.check() alone and of the whole AutoGen hook.

The hook is timed in separate processes, at a fixed clock time so that the decision mix never
depends on when the benchmark runs, and under two audit settings:

* output_suppressed: the audit record is built, but the logging module discards it;
* written_to_file: every record is written to a file.

Run: python -m benchmark.microbenchmarks --output-dir results/ijies_revision
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from typing import Any, Dict, Iterator, List

from autogen_core import AgentId, CancellationToken, FunctionCall, MessageContext
from autogen_core.tool_agent import ToolException

from agsl.engine import PolicyEngine
from agsl.parser import parse_policy
from benchmark.environment import describe_environment, pin_to_cpu, source_hashes
from governance.handler import GovernanceHandler
from governance.state import SessionState
from shared.config import AUDIT_LOGGER_NAME
from shared.models import PolicyQuery, make_default_context

AUDIT_MODES = ("output_suppressed", "written_to_file")
FIXED_TIME = datetime.datetime(2026, 6, 15, 12, 0, tzinfo=datetime.timezone.utc)


def percentiles(values: List[float]) -> Dict[str, float]:
    """Order statistics: the value at index floor(n * q) of the sorted sample."""
    if not values:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "mean": 0.0}
    s = sorted(values)
    n = len(s)
    return {
        "p50": round(s[int(n * 0.50)], 4),
        "p95": round(s[int(n * 0.95)], 4),
        "p99": round(s[int(n * 0.99)], 4),
        "max": round(s[-1], 4),
        "mean": round(sum(s) / n, 4),
    }


class AuditSink:
    def __init__(self, path: str) -> None:
        self._path = path

    def records_written(self) -> int:
        if not self._path:
            return 0
        with open(self._path, "r", encoding="utf-8") as f:
            return sum(1 for _ in f)


@contextlib.contextmanager
def audit_log(mode: str) -> Iterator[AuditSink]:
    """Set up audit logging for a timed run and put the previous logging state back afterwards."""
    if mode not in AUDIT_MODES:
        raise ValueError(mode)
    if mode == "output_suppressed":
        previous = logging.root.manager.disable
        logging.disable(logging.CRITICAL)
        try:
            yield AuditSink("")
        finally:
            logging.disable(previous)
        return
    audit = logging.getLogger(AUDIT_LOGGER_NAME)
    level, propagate = audit.level, audit.propagate
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "audit.jsonl")
        file_handler = logging.FileHandler(path, encoding="utf-8")
        audit.addHandler(file_handler)
        audit.setLevel(logging.INFO)
        audit.propagate = False
        try:
            yield AuditSink(path)
        finally:
            audit.removeHandler(file_handler)
            file_handler.close()
            audit.setLevel(level)
            audit.propagate = propagate


def run_engine_alone_benchmark(iterations: int = 100_000, warmup: int = 2_000) -> Dict[str, Any]:
    engine = PolicyEngine(parse_policy("""
    RULE RBAC-1 : SupportAgent cannot issueRefund ON ANY -> deny ;
    RULE RBAC-2 : BillingAgent cannot blacklistCustomer ON ANY -> deny ;
    RULE APPROVAL-1 : FinanceAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;
    RULE THRESHOLD-1 : EVERYONE cannot delegateTask ON ANY -> deny WHEN delegateTask COUNT >= 3 ;
    """))
    ctx = make_default_context()
    queries = [
        PolicyQuery(agent_id="DevAgent", action="deploy", resource="Staging", context=ctx),
        PolicyQuery(agent_id="SupportAgent", action="issueRefund", resource="ANY", context=ctx),
    ]
    for i in range(warmup):
        engine.check(queries[i % 2])

    by_query: Dict[str, List[float]] = {"no rule covers the call": [], "denied by one rule": []}
    kinds = list(by_query)
    decisions: Counter[str] = Counter()
    for i in range(iterations):
        q = queries[i % 2]
        t0 = time.perf_counter_ns()
        decision = engine.check(q)
        t1 = time.perf_counter_ns()
        by_query[kinds[i % 2]].append((t1 - t0) / 1000.0)
        decisions[decision.decision] += 1

    return {
        "timed_span": "engine.check(query) alone; synchronous memory lookup and rule matching",
        "policy_rules": 4,
        "query_mix": "alternating: a call that no rule covers (default allow) and a call denied by one rule",
        "iterations": iterations,
        "warmup_checks_discarded": warmup,
        "decisions": dict(decisions),
        "latency_us_by_query": {kind: percentiles(values) for kind, values in by_query.items()},
        "latency_us": percentiles([v for values in by_query.values() for v in values]),
        "reading_the_combined_figures": (
            "the two kinds of query take different times and each is half of the calls, so the combined median lies "
            "between the two groups; report the two kinds separately"
        ),
    }


HOOK_POLICY = """
RULE RBAC-1 : SupportAgent cannot issueRefund ON ANY -> deny ;
RULE S2-1 : ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME AFTER 17:00 ;
RULE S3-1 : FinanceAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;
RULE S4-1 : EVERYONE cannot delegateTask ON ANY -> deny WHEN delegateTask COUNT >= 1000000 ;
"""
HOOK_PAYLOADS = [
    ("SupportAgent", "issueRefund", {"resource": "ANY", "amount": 50}),
    ("ManagerAgent", "approveBudget", {"claim_id": "Claim123", "amount": 1000}),
    ("FinanceAgent", "transferFunds", {"account_id": "AccountB", "amount": 5000}),
    ("DelegatorAgent", "delegateTask", {"task_id": "Task1", "depth": 1}),
    ("DeveloperAgent", "queryStatus", {"environment": "production", "verbose": True}),
]


async def run_hook_worker(iterations: int, warmup: int, audit: str) -> Dict[str, Any]:
    """Time GovernanceHandler.on_send() in this process. Message construction is not timed."""
    state = SessionState()
    state.set_approval("SupervisorAgent", True)
    handler = GovernanceHandler(
        PolicyEngine(parse_policy(HOOK_POLICY)), session_state=state, time_provider=lambda: FIXED_TIME
    )
    sink = AgentId(type="sink", key="sink")
    latencies_us: List[float] = []
    decisions: Counter[str] = Counter()

    with audit_log(audit) as log:
        for i in range(warmup + iterations):
            agent, action, arguments = HOOK_PAYLOADS[i % len(HOOK_PAYLOADS)]
            context = MessageContext(
                sender=AgentId(type=agent, key="default"),
                topic_id=None,
                is_rpc=True,
                cancellation_token=CancellationToken(),
                message_id=f"m{i}",
            )
            message = FunctionCall(id=f"c{i}", name=action, arguments=json.dumps(arguments))
            t0 = time.perf_counter_ns()
            try:
                await handler.on_send(message, message_context=context, recipient=sink)
            except ToolException:
                pass
            t1 = time.perf_counter_ns()
            if i >= warmup:
                assert handler.last_decision is not None
                latencies_us.append((t1 - t0) / 1000.0)
                decisions[handler.last_decision.decision] += 1
        records = log.records_written()

    return {
        "audit": audit,
        "decisions": dict(decisions),
        "audit_records_written": max(0, records - warmup) if records else 0,
        "latency_us": percentiles(latencies_us),
    }


def run_hook_benchmark(iterations: int = 10_000, warmup: int = 500, process_runs: int = 5) -> Dict[str, Any]:
    runs: Dict[str, List[Dict[str, Any]]] = {mode: [] for mode in AUDIT_MODES}
    for run in range(process_runs):
        # Alternate which setting goes first, so slow drift does not favour one of them.
        for mode in AUDIT_MODES if run % 2 == 0 else AUDIT_MODES[::-1]:
            command = [sys.executable, "-m", "benchmark.microbenchmarks", "--hook-worker", mode,
                       "--iterations", str(iterations), "--warmup", str(warmup)]
            done = subprocess.run(command, capture_output=True, text=True, check=True)
            runs[mode].append(json.loads(done.stdout.strip().splitlines()[-1]))

    def spread(mode: str, p: str) -> Dict[str, float]:
        values = sorted(r["latency_us"][p] for r in runs[mode])
        return {"median": values[len(values) // 2], "min": values[0], "max": values[-1]}

    return {
        "timed_span": "GovernanceHandler.on_send(): argument parsing, context, engine check, enforcement, audit record",
        "iterations_per_process": iterations,
        "warmup_calls_discarded": warmup,
        "process_runs": process_runs,
        "clock_given_to_the_policy": FIXED_TIME.isoformat(),
        "payloads": [{"agent": a, "action": x, "arguments": y} for a, x, y in HOOK_PAYLOADS],
        "payload_origin": "synthetic multi-argument payloads shaped like the scenario tools, not recorded transcripts",
        "audit_settings": {
            "output_suppressed": "logging.disable(CRITICAL): the record is built and serialised, then discarded",
            "written_to_file": "every record written to a local file by logging.FileHandler",
        },
        "latency_us": {mode: {p: spread(mode, p) for p in ("p50", "p95", "p99")} for mode in AUDIT_MODES},
        "process_runs_raw": runs,
    }


def run_rule_scaling_benchmark(rule_counts: List[int] = [10, 100, 1000], iterations_per_size: int = 10_000) -> Dict[str, Any]:
    scaling_results: Dict[str, Any] = {}

    for count in rule_counts:
        rules_text_lines = []
        for r_i in range(count - 1):
            rules_text_lines.append(
                f"RULE R_{r_i} : Agent_{r_i % 10} can action_{r_i % 20} ON Resource_{r_i} -> allow ;"
            )
        # The rule the matching query hits, so that `count` rules are indexed in total
        rules_text_lines.append("RULE TARGET_RULE : TargetAgent cannot targetAction ON TargetRes -> deny ;")
        engine = PolicyEngine(parse_policy("\n".join(rules_text_lines)))

        ctx = make_default_context()
        q_match = PolicyQuery(agent_id="TargetAgent", action="targetAction", resource="TargetRes", context=ctx)
        q_miss = PolicyQuery(agent_id="TargetAgent", action="nonExistentAction", resource="ANY", context=ctx)

        # Warmup
        for _ in range(500):
            engine.check(q_match)
            engine.check(q_miss)

        by_query: Dict[str, List[float]] = {"matching query": [], "no rule for the action": []}
        for i in range(iterations_per_size):
            kind, q = ("matching query", q_match) if i % 2 == 0 else ("no rule for the action", q_miss)
            t0 = time.perf_counter_ns()
            engine.check(q)
            t1 = time.perf_counter_ns()
            by_query[kind].append((t1 - t0) / 1000.0)

        scaling_results[str(count)] = {
            **{kind: percentiles(values) for kind, values in by_query.items()},
            "both": percentiles([v for values in by_query.values() for v in values]),
        }

    return {
        "timed_span": "engine.check() by number of indexed rules (the matching rule included)",
        "iterations_per_size": iterations_per_size,
        "results_by_rule_count": scaling_results,
        "rule_scaling_workload_design": (
            "Workload design: 20 distinct actions are distributed across the synthetic rules (50 rules per action for 1,000 rules). "
            "The query pattern alternates 50% matching queries (O(1) hash table lookup on (action, resource)) and 50% non-matching queries "
            "where resource='ANY'. When resource='ANY', the engine conservatively checks deny/escalate rules by performing a linear scan "
            "over all 1,000 items in the index dictionary in pure Python bytecode. The two kinds of query are reported "
            "separately and together. The engine also copies its index on every check, so even a "
            "matching query gets slower as the number of indexed (action, resource) pairs grows."
        ),
    }


def run_history_scaling_benchmark(history_sizes: List[int] = [10, 100, 1000, 10_000], iterations: int = 10_000) -> Dict[str, Any]:
    policy_str = "RULE COUNT-1 : EVERYONE cannot act ON ANY -> deny WHEN act COUNT >= 50000 ;"
    engine = PolicyEngine(parse_policy(policy_str))

    results_by_size: Dict[str, Any] = {}

    for size in history_sizes:
        ctx = make_default_context()
        ctx["action_counts"] = {f"act_{j}": j for j in range(size - 1)}
        ctx["action_counts"]["act"] = 42

        q = PolicyQuery(agent_id="AgentA", action="act", resource="ANY", context=ctx)

        # Warmup
        for _ in range(500):
            engine.check(q)

        latencies_us: List[float] = []
        for _ in range(iterations):
            t0 = time.perf_counter_ns()
            engine.check(q)
            t1 = time.perf_counter_ns()
            latencies_us.append((t1 - t0) / 1000.0)

        results_by_size[str(size)] = percentiles(latencies_us)

    return {
        "timed_span": (
            "engine.check() of one COUNT rule by number of counted actions in a ready-made context; copying the "
            "session state into the context, which the hook does on every call, is not timed here"
        ),
        "iterations_per_size": iterations,
        "results_by_history_size": results_by_size,
    }


async def run_all_microbenchmarks() -> Dict[str, Any]:
    environment = describe_environment()
    t_start = time.perf_counter()
    report: Dict[str, Any] = {
        "metadata": {
            "data_source": "synthetic",
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "environment": environment,
            "source_sha256": source_hashes(
                "benchmark/microbenchmarks.py", "agsl/engine.py", "agsl/rules.py", "governance/handler.py",
                "governance/context.py", "governance/enforcement.py", "governance/state.py", "governance/audit.py",
            ),
        },
        "engine_alone": run_engine_alone_benchmark(),
        "hook": run_hook_benchmark(),
        "rule_scaling": run_rule_scaling_benchmark(),
        "history_scaling": run_history_scaling_benchmark(),
    }
    report["total_duration_s"] = round(time.perf_counter() - t_start, 2)
    return report


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default="results/_scratch")
    parser.add_argument("--hook-worker", choices=AUDIT_MODES)
    parser.add_argument("--iterations", type=int, default=10_000)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--cpu", type=int, help="pin the process, and its workers, to this logical CPU")
    args = parser.parse_args()
    if args.cpu is not None:
        pin_to_cpu(args.cpu)  # child processes inherit the affinity
    if args.hook_worker:
        print(json.dumps(asyncio.run(run_hook_worker(args.iterations, args.warmup, args.hook_worker))))
        return
    report = asyncio.run(run_all_microbenchmarks())
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, "microbenchmark_eval.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()

