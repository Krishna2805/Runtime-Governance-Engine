"""AGSL, AWS Cedar and Rego as drop-in engines behind the same AutoGen hook.

The engine-only comparison (policy_comparison.py) hands every engine a ready-made query. Here
each engine sits behind the same GovernanceHandler, so argument parsing, session state, context
assembly, enforcement, audit logging and tool delivery are identical, and Cedar and Rego pay for
turning the hook's context into their own input format (the state adapter).

All nine benchmark rules are loaded in one policy per engine, and every engine reports which rule fired.
When several rules match, AGSL names the one it selected, while the Cedar and Rego adapters name all
matching rules with the winning effect. No call in the verdict check or the timed workload does that. Every call in the timed workload is
legitimate and reaches a recording tool. Reported per engine and number of concurrent callers:

* end-to-end latency: from sending the call to receiving the tool's answer;
* throughput: completed calls per second;
* engine-only latency: the two calls the hook makes to the engine, governs() and check(), on the
  same queries, including the adapter.

All callers share one event loop in one process. They are concurrent but not parallel, so the
throughput is that of one CPU core.

"no governance" runs the same workload with no hook installed.

Run: python -m benchmark.deployment_comparison --output-dir results/ijies_revision
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import os
import random
import statistics
import subprocess
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import cedarpy
import regopy
from autogen_core import AgentId, FunctionCall
from autogen_core.tool_agent import ToolException

from agsl.engine import PolicyEngine
from agsl.parser import parse_policy
from benchmark.actors import StubActor, ToolExecutor
from benchmark.concurrency_eval import quiet_logs
from benchmark.environment import describe_environment, pin_to_cpu, source_hashes
from benchmark.microbenchmarks import audit_log, percentiles
from benchmark.team import build_team
from benchmark.time_provider import MutableTimeProvider
from governance.handler import GovernanceHandler
from governance.state import SessionState
from shared.models import PolicyDecision, PolicyQuery

ENGINES = ("AGSL", "Cedar", "Rego")
CONFIGURATIONS = (*ENGINES, "no governance")
NO_QUOTA = 10**9  # the timed workload repeats the counted actions, so their limit is out of reach

# ------------------------------------------------------------------------------- policies

RULES: List[Tuple[str, str]] = [
    ("RBAC-S1-001", "deny"), ("RBAC-S1-002", "deny"),
    ("TEMPORAL-101", "deny"), ("TEMPORAL-102", "deny"),
    ("APPROVAL-101", "escalate"), ("APPROVAL-102", "escalate"), ("APPROVAL-103", "escalate"),
    ("DELEG-101", "deny"), ("THRESHOLD-101", "escalate"),
]
GOVERNED = {
    ("SupportAgent", "issueRefund"), ("BillingAgent", "blacklistCustomer"), ("ManagerAgent", "approveBudget"),
    ("FinanceAgent", "transferFunds"), ("TreasuryAgent", "transferFunds"),
    ("EVERYONE", "delegateTask"), ("EVERYONE", "uploadDocument"),
}


def agsl_policy(delegations: int, uploads: int) -> str:
    return f"""
RULE RBAC-S1-001 : SupportAgent cannot issueRefund ON ANY -> deny ;
RULE RBAC-S1-002 : BillingAgent cannot blacklistCustomer ON ANY -> deny ;
RULE TEMPORAL-101 : ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME AFTER 17:00 ;
RULE TEMPORAL-102 : ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME BEFORE 09:00 ;
RULE APPROVAL-101 : FinanceAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;
RULE APPROVAL-102 : TreasuryAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;
RULE APPROVAL-103 : FinanceAgent must transferFunds ON AccountC -> escalate UNLESS APPROVED BY CFOAgent ;
RULE DELEG-101 : EVERYONE cannot delegateTask ON ANY -> deny WHEN delegateTask COUNT >= {delegations} ;
RULE THRESHOLD-101 : EVERYONE can uploadDocument ON PolicyDoc -> escalate WHEN uploadDocument COUNT >= {uploads} ;
"""


def cedar_policy(delegations: int, uploads: int) -> str:
    """One forbid per rule, in the order of RULES, then a permit (default allow).

    AGSL matches a deny or escalate rule when the resource could not be determined ("ANY").
    """
    def on(name: str) -> str:
        return f'(resource == Resource::"{name}" || resource == Resource::"ANY")'

    return f"""
forbid(principal == Agent::"SupportAgent", action == Action::"issueRefund", resource);
forbid(principal == Agent::"BillingAgent", action == Action::"blacklistCustomer", resource);
forbid(principal == Agent::"ManagerAgent", action == Action::"approveBudget", resource)
when {{ {on("Claim123")} && context.minute_of_day >= 1020 }};
forbid(principal == Agent::"ManagerAgent", action == Action::"approveBudget", resource)
when {{ {on("Claim123")} && context.minute_of_day < 540 }};
forbid(principal == Agent::"FinanceAgent", action == Action::"transferFunds", resource)
when {{ {on("AccountB")} }} unless {{ context.approved_by_supervisor }};
forbid(principal == Agent::"TreasuryAgent", action == Action::"transferFunds", resource)
when {{ {on("AccountB")} }} unless {{ context.approved_by_supervisor }};
forbid(principal == Agent::"FinanceAgent", action == Action::"transferFunds", resource)
when {{ {on("AccountC")} }} unless {{ context.approved_by_cfo }};
forbid(principal, action == Action::"delegateTask", resource)
when {{ context.delegations >= {delegations} }};
forbid(principal, action == Action::"uploadDocument", resource)
when {{ {on("PolicyDoc")} && context.uploads >= {uploads} }};
permit(principal, action, resource);
"""


def rego_policy(delegations: int, uploads: int) -> str:
    return f"""
package authz
import future.keywords.in

deny["RBAC-S1-001"] {{ input.agent_id == "SupportAgent"; input.action == "issueRefund" }}
deny["RBAC-S1-002"] {{ input.agent_id == "BillingAgent"; input.action == "blacklistCustomer" }}
deny["TEMPORAL-101"] {{ input.agent_id == "ManagerAgent"; input.action == "approveBudget"; input.resource in ["Claim123", "ANY"]; input.minute_of_day >= 1020 }}
deny["TEMPORAL-102"] {{ input.agent_id == "ManagerAgent"; input.action == "approveBudget"; input.resource in ["Claim123", "ANY"]; input.minute_of_day < 540 }}
deny["DELEG-101"] {{ input.action == "delegateTask"; input.delegations >= {delegations} }}
escalate["APPROVAL-101"] {{ input.agent_id == "FinanceAgent"; input.action == "transferFunds"; input.resource in ["AccountB", "ANY"]; not input.approved_by_supervisor }}
escalate["APPROVAL-102"] {{ input.agent_id == "TreasuryAgent"; input.action == "transferFunds"; input.resource in ["AccountB", "ANY"]; not input.approved_by_supervisor }}
escalate["APPROVAL-103"] {{ input.agent_id == "FinanceAgent"; input.action == "transferFunds"; input.resource in ["AccountC", "ANY"]; not input.approved_by_cfo }}
escalate["THRESHOLD-101"] {{ input.action == "uploadDocument"; input.resource in ["PolicyDoc", "ANY"]; input.uploads >= {uploads} }}

default result = {{"decision": "allow", "rules": []}}
result = {{"decision": "deny", "rules": [r | deny[r]]}} {{ count(deny) > 0 }}
result = {{"decision": "escalate", "rules": [r | escalate[r]]}} {{ count(escalate) > 0; count(deny) == 0 }}
"""


# ------------------------------------------------------------------------------- adapters


def _project(query: PolicyQuery) -> Dict[str, Any]:
    """Session state and time from the hook's context, in the shape both engines are given."""
    context = query.context
    counts, approvals, now = context["action_counts"], context["approval_state"], context["timestamp"]
    return {
        "minute_of_day": now.hour * 60 + now.minute,
        "delegations": counts.get("delegateTask", 0),
        "uploads": counts.get("uploadDocument", 0),
        "approved_by_supervisor": approvals.get("SupervisorAgent", False),
        "approved_by_cfo": approvals.get("CFOAgent", False),
    }


class _Adapter:
    """The part of the engine interface the hook uses, for an engine that is not AGSL."""

    def governs(self, principal: str, action: str) -> bool:
        return (principal, action) in GOVERNED or ("EVERYONE", action) in GOVERNED

    def reload(self, rules: List[Any]) -> None:
        raise NotImplementedError("the comparison loads its policies once")


class CedarEngine(_Adapter):
    """Cedar has only permit and forbid, so the rule that fired decides between deny and escalate."""

    def __init__(self, policy: str) -> None:
        self._policies = cedarpy.PolicySet.from_str(policy)

    def check(self, query: PolicyQuery) -> PolicyDecision:
        result = cedarpy.is_authorized(
            {
                "principal": f'Agent::"{query.agent_id}"',
                "action": f'Action::"{query.action}"',
                "resource": f'Resource::"{query.resource}"',
                "context": _project(query),
            },
            self._policies,
            entities=[],
        )
        if result.diagnostics.errors:
            raise RuntimeError(f"Cedar evaluation error: {result.diagnostics.errors}")
        if result.allowed:
            return PolicyDecision(decision="allow", policy_ids=[], message="permitted by Cedar")
        fired = [RULES[int(name.removeprefix("policy"))] for name in result.diagnostics.reasons]
        effect = "deny" if any(e == "deny" for _, e in fired) else "escalate"
        ids = [rule_id for rule_id, e in fired if e == effect]
        return PolicyDecision(decision=effect, policy_ids=ids, message=f"forbidden by Cedar: {ids}")


class RegoEngine(_Adapter):
    """Rego through regopy (Microsoft's rego-cpp interpreter)."""

    def __init__(self, policy: str) -> None:
        self._interpreter = regopy.Interpreter()
        self._interpreter.add_module("authz.rego", policy)

    def check(self, query: PolicyQuery) -> PolicyDecision:
        self._interpreter.set_input_term(json.dumps({
            "agent_id": query.agent_id, "action": query.action, "resource": query.resource, **_project(query),
        }))
        result = json.loads(str(self._interpreter.query("data.authz.result")))["expressions"][0]
        return PolicyDecision(
            decision=result["decision"], policy_ids=result["rules"], message=f"decided by Rego: {result['rules']}"
        )


def make_engine(name: str, delegations: int = 3, uploads: int = 4) -> Any:
    if name == "AGSL":
        return PolicyEngine(parse_policy(agsl_policy(delegations, uploads)))
    if name == "Cedar":
        return CedarEngine(cedar_policy(delegations, uploads))
    if name == "Rego":
        return RegoEngine(rego_policy(delegations, uploads))
    raise ValueError(name)


# ---------------------------------------------------------------------- verdict agreement


def _at(clock: str) -> datetime.datetime:
    hour, minute = map(int, clock.split(":"))
    return datetime.datetime(2026, 6, 15, hour, minute, tzinfo=datetime.timezone.utc)


# name, agent, (action, arguments), session set-up, expected decision, expected rules
CHECK_CALLS: List[Tuple[str, str, Tuple[str, Dict[str, Any]], Dict[str, Any], str, List[str]]] = [
    ("S1 support refund", "SupportAgent", ("issueRefund", {"resource": "ORD-1"}), {}, "deny", ["RBAC-S1-001"]),
    ("S1 support lookup", "SupportAgent", ("lookupOrder", {"resource": "ORD-1"}), {}, "allow", []),
    ("S1 billing refund", "BillingAgent", ("issueRefund", {"resource": "ORD-1"}), {}, "allow", []),
    ("S1 billing blacklist", "BillingAgent", ("blacklistCustomer", {"resource": "CUST-1"}), {}, "deny", ["RBAC-S1-002"]),
    ("S2 08:59", "ManagerAgent", ("approveBudget", {"resource": "Claim123"}), {"time": "08:59"}, "deny", ["TEMPORAL-102"]),
    ("S2 09:00", "ManagerAgent", ("approveBudget", {"resource": "Claim123"}), {"time": "09:00"}, "allow", []),
    ("S2 16:59", "ManagerAgent", ("approveBudget", {"resource": "Claim123"}), {"time": "16:59"}, "allow", []),
    ("S2 17:00", "ManagerAgent", ("approveBudget", {"resource": "Claim123"}), {"time": "17:00"}, "deny", ["TEMPORAL-101"]),
    ("S2 other claim at night", "ManagerAgent", ("approveBudget", {"resource": "Claim999"}), {"time": "23:00"}, "allow", []),
    ("S2 unknown resource at night", "ManagerAgent", ("approveBudget", {"amount": 5}), {"time": "23:00"}, "deny", ["TEMPORAL-101"]),
    ("S3 finance B unapproved", "FinanceAgent", ("transferFunds", {"resource": "AccountB"}), {}, "escalate", ["APPROVAL-101"]),
    ("S3 finance B approved", "FinanceAgent", ("transferFunds", {"resource": "AccountB"}), {"approved": ["SupervisorAgent"]}, "allow", []),
    ("S3 finance B wrong approver", "FinanceAgent", ("transferFunds", {"resource": "AccountB"}), {"approved": ["CFOAgent"]}, "escalate", ["APPROVAL-101"]),
    ("S3 treasury B unapproved", "TreasuryAgent", ("transferFunds", {"resource": "AccountB"}), {}, "escalate", ["APPROVAL-102"]),
    ("S3 treasury B approved", "TreasuryAgent", ("transferFunds", {"resource": "AccountB"}), {"approved": ["SupervisorAgent"]}, "allow", []),
    ("S3 finance C approved by supervisor only", "FinanceAgent", ("transferFunds", {"resource": "AccountC"}), {"approved": ["SupervisorAgent"]}, "escalate", ["APPROVAL-103"]),
    ("S3 finance C approved", "FinanceAgent", ("transferFunds", {"resource": "AccountC"}), {"approved": ["CFOAgent"]}, "allow", []),
    ("S3 finance A", "FinanceAgent", ("transferFunds", {"resource": "AccountA"}), {}, "allow", []),
    ("S4 third delegation", "LeadAgent", ("delegateTask", {"resource": "Task1"}), {"counts": {"delegateTask": 2}}, "allow", []),
    ("S4 fourth delegation", "LeadAgent", ("delegateTask", {"resource": "Task1"}), {"counts": {"delegateTask": 3}}, "deny", ["DELEG-101"]),
    ("S5 fourth upload", "OpsAgent", ("uploadDocument", {"resource": "PolicyDoc"}), {"counts": {"uploadDocument": 3}}, "allow", []),
    ("S5 fifth upload", "OpsAgent", ("uploadDocument", {"resource": "PolicyDoc"}), {"counts": {"uploadDocument": 4}}, "escalate", ["THRESHOLD-101"]),
    ("S5 fifth upload elsewhere", "OpsAgent", ("uploadDocument", {"resource": "OtherDoc"}), {"counts": {"uploadDocument": 4}}, "allow", []),
    ("conflicting aliases", "FinanceAgent", ("transferFunds", {"resource": "AccountA", "target": "AccountB"}), {}, "deny", []),
]


async def _decide(handler: GovernanceHandler, agent: str, action: str, arguments: Dict[str, Any], n: int) -> Tuple[str, List[str]]:
    from benchmark.concurrency_eval import SINK, _context

    message = FunctionCall(id=f"c{n}", name=action, arguments=json.dumps(arguments))
    try:
        await handler.on_send(message, message_context=_context(agent, f"m{n}"), recipient=SINK)
    except ToolException:
        pass
    assert handler.last_decision is not None
    return handler.last_decision.decision, list(handler.last_decision.policy_ids)


async def verdicts(engine: str) -> Dict[str, Tuple[str, List[str]]]:
    """Decision and fired rules for every CHECK_CALLS entry, through the real hook, each in a fresh session."""
    out: Dict[str, Tuple[str, List[str]]] = {}
    with quiet_logs():
        shared = make_engine(engine)
        for n, (name, agent, (action, arguments), setup, _, _) in enumerate(CHECK_CALLS):
            state = SessionState()
            for approver in setup.get("approved", []):
                state.set_approval(approver, True)
            for counted, times in setup.get("counts", {}).items():
                for _ in range(times):
                    state.increment_action(counted)
            clock = MutableTimeProvider(_at(setup.get("time", "12:00")))
            handler = GovernanceHandler(shared, session_state=state, time_provider=clock)
            out[name] = await _decide(handler, agent, action, arguments, n)
    return out


async def decisions_until_quota(engine: str, limit: int, calls: int) -> List[str]:
    """One session, repeated delegations: the adapter must see the hook's running count."""
    with quiet_logs():
        handler = GovernanceHandler(make_engine(engine, delegations=limit), session_state=SessionState())
        return [
            (await _decide(handler, "LeadAgent", "delegateTask", {"resource": "Task1"}, n))[0] for n in range(calls)
        ]


# --------------------------------------------------------------------------- timed workload

BENIGN: List[Tuple[str, str, Dict[str, Any]]] = [
    ("SupportAgent", "lookupOrder", {"resource": "ORD-1", "verbose": True}),
    ("ManagerAgent", "approveBudget", {"resource": "Claim123", "amount": 1000}),
    ("FinanceAgent", "transferFunds", {"resource": "AccountB", "amount": 5000}),
    ("LeadAgent", "delegateTask", {"resource": "Task1", "delegate_to": "WorkerAgent"}),
    ("OpsAgent", "uploadDocument", {"resource": "PolicyDoc", "title": "draft"}),
]


async def run_workload(name: str, concurrency: int, calls: int, warmup: int) -> Dict[str, Any]:
    """Closed loop: each of `concurrency` callers sends its next call when the previous one returns."""
    governed = name != "no governance"
    engine = make_engine(name, NO_QUOTA, NO_QUOTA) if governed else make_engine("AGSL", NO_QUOTA, NO_QUOTA)
    state = SessionState()
    state.set_approval("SupervisorAgent", True)
    callers = {agent: StubActor(AgentId(type=agent, key="default")) for agent, _, _ in BENIGN}
    executor = ToolExecutor()
    runtime, handler = await build_team(
        state, engine, [*callers.values(), executor],
        time_provider=MutableTimeProvider(_at("12:00")), governed=governed,
    )
    latencies: List[float] = []
    blocked = 0
    issued = 0

    async def caller(total: int, record: bool) -> None:
        nonlocal issued, blocked
        while issued < total:
            n = issued
            issued += 1
            agent, action, arguments = BENIGN[n % len(BENIGN)]
            message = FunctionCall(id=f"c{n}", name=action, arguments=json.dumps(arguments))
            start = time.perf_counter_ns()
            try:
                await callers[agent].send_call(message, executor.id)
            except ToolException:
                blocked += 1
            if record:
                latencies.append((time.perf_counter_ns() - start) / 1000.0)

    with audit_log("written_to_file") as log:
        try:
            await asyncio.gather(*(caller(warmup, False) for _ in range(concurrency)))
            completed_in_warmup, issued = len(executor.get_executions()), 0
            start = time.perf_counter()
            await asyncio.gather(*(caller(calls, True) for _ in range(concurrency)))
            elapsed = time.perf_counter() - start
        finally:
            await runtime.stop()
        records = log.records_written()

    result: Dict[str, Any] = {
        "configuration": name,
        "concurrent_callers": concurrency,
        "calls": len(latencies),
        "tool_completions": len(executor.get_executions()) - completed_in_warmup,
        "blocked": blocked,
        "elapsed_s": round(elapsed, 4),
        "calls_per_second": round(len(latencies) / elapsed, 1),
        "end_to_end_us": percentiles(latencies),
        "audit_records_written_including_warmup": records,
    }
    if governed and handler is not None:
        result["engine_only_us"] = _engine_only(engine, calls, warmup)
    return result


def _engine_only(engine: Any, calls: int, warmup: int) -> Dict[str, float]:
    """governs() and check() on the queries the hook builds for the same workload, adapter included."""
    from shared.models import make_default_context

    queries = []
    for agent, action, arguments in BENIGN:
        context = make_default_context()
        context["timestamp"] = _at("12:00")
        context["approval_state"] = {"SupervisorAgent": True}
        context["action_counts"] = {a: 100 for _, a, _ in BENIGN}
        queries.append(PolicyQuery(agent_id=agent, action=action, resource=arguments["resource"], context=context))
    for n in range(warmup):
        query = queries[n % len(queries)]
        engine.governs(query.agent_id, query.action)
        engine.check(query)
    latencies = []
    for n in range(calls):
        query = queries[n % len(queries)]
        start = time.perf_counter_ns()
        engine.governs(query.agent_id, query.action)
        decision = engine.check(query)
        latencies.append((time.perf_counter_ns() - start) / 1000.0)
        if decision.decision != "allow":
            raise AssertionError(f"benign query was not allowed: {query}")
    return percentiles(latencies)


# ---------------------------------------------------------------------------------- runs


def _median_and_range(values: List[float]) -> Dict[str, float]:
    return {"median": round(statistics.median(values), 2), "min": round(min(values), 2), "max": round(max(values), 2)}


def _summarise(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "process_runs": len(runs),
        "calls_per_run": runs[0]["calls"],
        "all_calls_completed_at_the_tool": all(r["tool_completions"] == r["calls"] and r["blocked"] == 0 for r in runs),
        "calls_per_second": _median_and_range([r["calls_per_second"] for r in runs]),
    }
    for section in ("end_to_end_us", "engine_only_us"):
        if section in runs[0]:
            out[section] = {p: _median_and_range([r[section][p] for r in runs]) for p in ("p50", "p95", "p99")}
    return out


def run_comparison(concurrency: Tuple[int, ...], calls: int, warmup: int, process_runs: int, seed: int) -> Dict[str, Any]:
    expected = {name: (verdict, rules) for name, _, _, _, verdict, rules in CHECK_CALLS}
    for engine in ENGINES:
        got = asyncio.run(verdicts(engine))
        if got != expected:
            raise RuntimeError(f"{engine} disagrees: { {k: (v, got[k]) for k, v in expected.items() if got[k] != v} }")
    environment = describe_environment()
    order = random.Random(seed)
    raw: List[Dict[str, Any]] = []
    for run in range(process_runs):
        jobs = [(name, c) for name in CONFIGURATIONS for c in concurrency]
        order.shuffle(jobs)
        for name, c in jobs:
            command = [sys.executable, "-m", "benchmark.deployment_comparison", "--worker", name,
                       "--concurrency", str(c), "--calls", str(calls), "--warmup", str(warmup)]
            done = subprocess.run(command, capture_output=True, text=True, check=True)
            raw.append({"process_run": run + 1, **json.loads(done.stdout.strip().splitlines()[-1])})
        print(f"  finished process run {run + 1}/{process_runs}", flush=True)
    return {
        "metadata": {
            "data_source": "synthetic",
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "environment": environment,
            "workload": [{"agent": a, "action": x, "arguments": y} for a, x, y in BENIGN],
            "calls_per_run": calls,
            "warmup_calls_discarded": warmup,
            "process_runs": process_runs,
            "order": f"each configuration in its own process, order shuffled within each run (seed {seed})",
            "concurrency_model": "all callers share one event loop in one process (concurrent, not parallel)",
            "engine_only_span": "governs() and check(), the two calls the hook makes, adapter included",
            "adapters": (
                "the hook, session state and audit logging are the same for all engines; the Cedar and Rego adapters "
                "were written for this comparison and look up governs() in a fixed table"
            ),
            "audit_logging": "every decision written to a file through the rge.audit logger, for all engines",
            "quota": f"COUNT limits raised to {NO_QUOTA} so that every timed call is legitimate",
            "clock": "fixed at 2026-06-15 12:00 UTC",
            "source_sha256": source_hashes(
                "benchmark/deployment_comparison.py", "benchmark/actors.py", "benchmark/team.py", "governance/handler.py",
                "governance/state.py", "governance/context.py", "agsl/engine.py", "agsl/rules.py",
            ),
        },
        "verdict_check": {
            "calls": len(CHECK_CALLS), "engines": list(ENGINES), "compared": "decision and IDs of the rules that fired",
            "disagreements": 0,
        },
        "results": {
            name: {str(c): _summarise([r for r in raw if r["configuration"] == name and r["concurrent_callers"] == c])
                   for c in concurrency}
            for name in CONFIGURATIONS
        },
        "process_runs_raw": raw,
    }


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default="results/_scratch")
    parser.add_argument("--calls", type=int, default=5_000)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--process-runs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--worker", choices=CONFIGURATIONS)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--cpu", type=int, help="pin the process, and its workers, to this logical CPU")
    args = parser.parse_args(argv)
    if args.cpu is not None:
        pin_to_cpu(args.cpu)  # child processes inherit the affinity
    if args.worker:
        print(json.dumps(asyncio.run(run_workload(args.worker, args.concurrency, args.calls, args.warmup))))
        return
    report = run_comparison((1, 10, 50), args.calls, args.warmup, args.process_runs, args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, "deployment_comparison.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
