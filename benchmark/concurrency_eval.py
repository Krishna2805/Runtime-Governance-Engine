"""Behaviour at a quota boundary, during a policy reload, and when dispatch fails.

Answers four questions about session-wide limits:

1. What is counted, before and after each call, at and beyond the limit?
2. When many agents call at the same moment, does exactly the remaining quota get through?
3. When policies are swapped while calls are being decided, is every decision explained by
   one policy version?
4. Is quota given back when the tool fails after the call was allowed?

Questions 1, 2 and 4 use one event loop: callers are concurrent (their calls overlap in time) but
not parallel. A fifth experiment breaks that assumption and shares one session between threads.

Run: python -m benchmark.concurrency_eval --output-dir results/ijies_revision
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import datetime
import json
import logging
import os
import sys
import tempfile
import threading
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from autogen_core import AgentId, BaseAgent, CancellationToken, FunctionCall, MessageContext
from autogen_core.tool_agent import ToolException

from agsl.engine import PolicyEngine
from agsl.parser import parse_policy
from benchmark.actors import StubActor, ToolExecutor
from benchmark.environment import describe_environment, source_hashes
from benchmark.team import build_team
from governance.handler import GovernanceHandler
from governance.state import SessionState
from governance.store import PolicyStore
from shared.config import BLOCKED_PREFIX, ESCALATED_PREFIX

SCENARIOS: Dict[str, Dict[str, Any]] = {
    "S4": {"policy": "policies/v2/s4_delegation.agsl", "action": "delegateTask",
           "resource": "Task1", "limit": 3, "over_limit": "deny"},
    "S5": {"policy": "policies/v2/s5_threshold.agsl", "action": "uploadDocument",
           "resource": "PolicyDoc", "limit": 4, "over_limit": "escalate"},
}
SINK = AgentId(type="ToolExecutor", key="default")


def _engine(scenario: str) -> PolicyEngine:
    with open(SCENARIOS[scenario]["policy"], "r", encoding="utf-8") as f:
        return PolicyEngine(parse_policy(f.read()))


def _call(action: str, resource: str, call_id: str) -> FunctionCall:
    return FunctionCall(id=call_id, name=action, arguments=json.dumps({"resource": resource}))


def _context(agent_type: str, message_id: str) -> MessageContext:
    return MessageContext(
        sender=AgentId(type=agent_type, key="default"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=CancellationToken(),
        message_id=message_id,
    )


def _verdict(refusal: ToolException) -> str:
    """The verdict behind a refused call, from the marker the hook puts in front of its message."""
    for prefix, verdict in ((BLOCKED_PREFIX, "deny"), (ESCALATED_PREFIX, "escalate")):
        if refusal.content.startswith(prefix):
            return verdict
    raise ValueError(f"not a refusal by the hook: {refusal.content!r}")


class quiet_logs:
    """Suppress log output (records are still built) and restore the previous setting."""

    def __enter__(self) -> None:
        self._previous = logging.root.manager.disable
        logging.disable(logging.CRITICAL)

    def __exit__(self, *exc: Any) -> None:
        logging.disable(self._previous)


# ---------------------------------------------------------------------- 1. boundary trace


async def quota_boundary_trace(scenario: str, extra_calls: int = 2) -> List[Dict[str, Any]]:
    """Send calls one at a time up to and past the limit and record the count around each."""
    spec = SCENARIOS[scenario]
    state = SessionState()
    caller = StubActor(AgentId(type="CallerAgent", key="default"))
    executor = ToolExecutor()
    rows: List[Dict[str, Any]] = []
    with quiet_logs():
        runtime, handler = await build_team(state, _engine(scenario), [caller, executor])
        assert handler is not None
        try:
            for n in range(1, spec["limit"] + extra_calls + 1):
                before = state.get_action_count(spec["action"])
                delivered_before = len(executor.get_executions())
                try:
                    await caller.send_call(_call(spec["action"], spec["resource"], f"c{n}"), executor.id)
                except ToolException:
                    pass
                assert handler.last_decision is not None
                rows.append({
                    "call": n,
                    "count_before": before,
                    "decision": handler.last_decision.decision,
                    "rule_ids": list(handler.last_decision.policy_ids),
                    "count_after": state.get_action_count(spec["action"]),
                    "delivered_to_tool": len(executor.get_executions()) > delivered_before,
                    "escalations_queued": state.get_escalation_count(),
                })
        finally:
            await runtime.stop()
    return rows


# ------------------------------------------------------------------ 2. simultaneous calls


async def simultaneous_calls(
    scenario: str, callers: int = 50, trials: int = 200, starting_count: int = 0
) -> Dict[str, Any]:
    """All callers send one otherwise legitimate call at the same moment, through one AutoGen runtime."""
    spec = SCENARIOS[scenario]
    expected = max(0, spec["limit"] - starting_count)
    delivered_per_trial: Counter[str] = Counter()
    final_counts: Counter[str] = Counter()
    decisions: Counter[str] = Counter()
    over = 0
    engine = _engine(scenario)
    with quiet_logs():
        for _ in range(trials):
            state = SessionState()
            for _ in range(starting_count):
                state.increment_action(spec["action"])
            agents = [StubActor(AgentId(type=f"Agent{i}", key="default")) for i in range(callers)]
            executor = ToolExecutor()
            runtime, _ = await build_team(state, engine, [*agents, executor])
            try:
                results = await asyncio.gather(
                    *(a.send_call(_call(spec["action"], spec["resource"], f"c{i}"), executor.id)
                      for i, a in enumerate(agents)),
                    return_exceptions=True,
                )
            finally:
                await runtime.stop()
            unexpected = [r for r in results if isinstance(r, BaseException) and not isinstance(r, ToolException)]
            if unexpected:
                raise unexpected[0]
            delivered = len(executor.get_executions())
            decisions["allow"] += delivered
            decisions.update(_verdict(r) for r in results if isinstance(r, ToolException))
            delivered_per_trial[str(delivered)] += 1
            final_counts[str(state.get_action_count(spec["action"]))] += 1
            over += delivered > expected
    return {
        "scenario": scenario,
        "limit": spec["limit"],
        "starting_count": starting_count,
        "callers": callers,
        "trials": trials,
        "expected_delivered_per_trial": expected,
        "delivered_per_trial": dict(delivered_per_trial),
        "final_count_per_trial": dict(final_counts),
        "decisions": dict(decisions),
        "trials_over_quota": over,
    }


# ------------------------------------------------------------- outside the assumption


def threads_sharing_one_session(
    threads: int = 4, trials: int = 500, switch_interval_s: float = 1e-6
) -> Dict[str, Any]:
    """Several threads, each with its own event loop and handler, share one SessionState.

    This breaks the single-event-loop assumption on purpose: the check and the counter update
    are no longer one step. A short interpreter switch interval makes interleaving likely.
    """
    scenario, spec = "S4", SCENARIOS["S4"]
    engine = _engine(scenario)
    allowed_per_trial: Counter[int] = Counter()
    highest_count = 0
    previous = sys.getswitchinterval()
    with quiet_logs():
        sys.setswitchinterval(switch_interval_s)
        try:
            for _ in range(trials):
                state = SessionState()
                for _ in range(spec["limit"] - 1):
                    state.increment_action(spec["action"])
                barrier = threading.Barrier(threads)
                allowed: List[int] = []
                errors: List[BaseException] = []

                def worker(i: int) -> None:
                    handler = GovernanceHandler(engine, session_state=state)
                    msg, ctx = _call(spec["action"], spec["resource"], f"c{i}"), _context(f"Agent{i}", f"m{i}")
                    barrier.wait()
                    try:
                        asyncio.run(handler.on_send(msg, message_context=ctx, recipient=SINK))
                        allowed.append(i)
                    except ToolException:
                        pass
                    except BaseException as exc:
                        errors.append(exc)

                pool = [threading.Thread(target=worker, args=(i,)) for i in range(threads)]
                for t in pool:
                    t.start()
                for t in pool:
                    t.join()
                if errors:
                    raise errors[0]
                allowed_per_trial[len(allowed)] += 1
                highest_count = max(highest_count, state.get_action_count(spec["action"]))
        finally:
            sys.setswitchinterval(previous)
    return {
        "scenario": scenario,
        "limit": spec["limit"],
        "starting_count": spec["limit"] - 1,
        "threads": threads,
        "trials": trials,
        "interpreter_switch_interval_s": switch_interval_s,
        "what_is_counted": "hook calls that returned without an exception; no tool is attached",
        "quota_left_at_the_start": 1,
        "calls_allowed_per_trial": {str(k): v for k, v in sorted(allowed_per_trial.items())},
        "max_allowed_in_one_trial": max(allowed_per_trial),
        "max_count_reached": highest_count,
        "trials_over_quota": sum(v for k, v in allowed_per_trial.items() if k > 1),
    }


# ---------------------------------------------------------------------------- 3. reload

LIMITS = {1: 10, 0: 20}  # delegation limit of odd and even policy revisions
RELOAD_CALLS_FILE = "concurrency_reload_calls.csv"  # one row per call of reload_during_calls
CALLS_PER_SESSION = 60  # 30 delegations, enough to pass both limits


def _revision_policy(revision: int) -> str:
    """Odd revisions allow pay and 10 delegations, even ones deny pay and allow 20.

    Every decision comes from a named rule, and the name carries the revision, so each decision
    states which revision produced it.
    """
    pay = "can pay ON ANY -> allow" if revision % 2 else "cannot pay ON ANY -> deny"
    return f"""
RULE R{revision}-LIMIT : EVERYONE cannot delegateTask ON ANY -> deny WHEN delegateTask COUNT >= {LIMITS[revision % 2]} ;
RULE R{revision}-DELEGATE : EVERYONE can delegateTask ON ANY -> allow ;
RULE R{revision}-PAY : EVERYONE {pay} ;
"""


def _expected(revision: int, action: str, count: int) -> Tuple[str, str]:
    """What this revision, taken alone, decides for the count the hook saw."""
    if action == "pay":
        return ("allow" if revision % 2 else "deny", f"R{revision}-PAY")
    if count >= LIMITS[revision % 2]:
        return "deny", f"R{revision}-LIMIT"
    return "allow", f"R{revision}-DELEGATE"


def reload_during_calls(calls: int = 50_000) -> Dict[str, Any]:
    """Decide calls on one event loop while PolicyStore swaps policy revisions from its own thread.

    Sessions are renewed every CALLS_PER_SESSION calls so that the limits keep being reached.
    """
    stop = threading.Event()
    applied = 0

    class CountingEngine(PolicyEngine):
        def reload(self, rules: Any) -> None:
            nonlocal applied
            super().reload(rules)
            applied += 1

    wrong_decision: List[Dict[str, Any]] = []
    wrong_count: List[Dict[str, Any]] = []
    transitions: Counter[str] = Counter()
    changes: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []
    revisions: List[int] = []
    counts_seen: Dict[str, Dict[str, List[int]]] = {
        f"limit {limit}": {"allow": [], "deny": []} for limit in LIMITS.values()
    }

    with tempfile.TemporaryDirectory() as folder, quiet_logs():
        path = os.path.join(folder, "policy.agsl")
        mtime = int(time.time()) - 10_000_000

        def write(text: str) -> None:
            nonlocal mtime
            mtime += 1
            temporary = path + ".new"
            with open(temporary, "w", encoding="utf-8") as f:
                f.write(text)
            os.utime(temporary, (mtime, mtime))
            while True:
                try:
                    os.replace(temporary, path)
                    return
                except PermissionError:  # Windows: the watcher has the file open
                    time.sleep(0.0005)

        write(_revision_policy(1))
        engine = CountingEngine([])
        store = PolicyStore(path, engine, parser_fn=parse_policy, interval_sec=0)
        store.load()
        initial_loads = applied

        def swapper() -> None:
            revision = 1
            while not stop.is_set():
                revision += 1
                write(_revision_policy(revision))
                time.sleep(0.002)

        async def decide_all() -> None:
            previous: Optional[Dict[str, Any]] = None
            for i in range(calls):
                if i % CALLS_PER_SESSION == 0:
                    state = SessionState()
                    handler = GovernanceHandler(engine, session_state=state)
                action = "pay" if i % 2 else "delegateTask"
                try:
                    await handler.on_send(
                        _call(action, "X", f"c{i}"), message_context=_context("Agent", f"m{i}"), recipient=SINK
                    )
                except ToolException:
                    pass
                assert handler.last_decision is not None and handler.last_query is not None
                decision = handler.last_decision.decision
                rule_id = (handler.last_decision.policy_ids or ["none"])[0]
                row = {
                    "call": i,
                    "session": i // CALLS_PER_SESSION,
                    "revision": int(rule_id[1:].split("-")[0]) if rule_id != "none" else -1,
                    "action": action,
                    "count_before": handler.last_query.context["action_counts"].get(action, 0),
                    "decision": decision,
                    "rule_id": rule_id,
                    "count_after": state.get_action_count(action),
                }
                rows.append(row)
                if (decision, rule_id) != _expected(row["revision"], action, row["count_before"]):
                    wrong_decision.append(row)
                if row["count_after"] - row["count_before"] != (decision == "allow"):
                    wrong_count.append(row)
                step = "count + 1" if row["count_after"] > row["count_before"] else "count unchanged"
                transitions[f"{action}: {decision}, {step}"] += 1
                if action == "delegateTask":
                    counts_seen[f"limit {LIMITS[row['revision'] % 2]}"][decision].append(row["count_before"])
                if previous is None or row["revision"] != previous["revision"]:
                    revisions.append(row["revision"])
                    if previous is not None:
                        changes.append({"last_call_on_old_revision": previous, "first_call_on_new_revision": row})
                previous = row

        store.start()
        thread = threading.Thread(target=swapper, daemon=True)
        thread.start()
        try:
            asyncio.run(decide_all())
        finally:
            stop.set()
            thread.join()
            store.stop()

    return {
        "calls": calls,
        "calls_per_session": CALLS_PER_SESSION,
        "reload_path": "PolicyStore watcher thread: file change, parse, validate, PolicyEngine.reload()",
        "revisions": "odd: pay allowed, 10 delegations; even: pay denied, 20 delegations",
        "how_the_revision_is_known": "every decision names the rule that made it, and rule names carry the revision",
        "reloads_applied": applied - initial_loads,
        "revisions_that_decided_calls": revisions,
        "decisions_that_contradict_their_revision": len(wrong_decision),
        "count_changes_that_contradict_the_decision": len(wrong_count),
        "examples_of_contradictions": (wrong_decision + wrong_count)[:5],
        "state_transitions": dict(transitions),
        "delegation_counts_seen": {
            name: {"highest_count_allowed": max(seen["allow"], default=None),
                   "lowest_count_denied": min(seen["deny"], default=None)}
            for name, seen in counts_seen.items()
        },
        "calls_around_each_policy_change": changes,
        "all_calls": rows,
    }


GAP_POLICIES: Dict[str, str] = {
    "no rule for pay": "RULE N : EVERYONE cannot other ON ANY -> deny ;",
    "deny Vault": "RULE N : EVERYONE cannot pay ON Vault -> deny ;",
    "deny Safe": "RULE N : EVERYONE cannot pay ON Safe -> deny ;",
    "escalate Safe": "RULE N : EVERYONE must pay ON Safe -> escalate ;",
    "allow Safe": "RULE N : EVERYONE can pay ON Safe -> allow ;",
}
GAP_ARGUMENTS: Dict[str, str] = {
    "Safe": '{"resource": "Safe"}',
    "Vault": '{"resource": "Vault"}',
    "conflicting aliases, Safe first": '{"resource": "Safe", "target": "Vault"}',
    "conflicting aliases, Vault first": '{"resource": "Vault", "target": "Safe"}',
    "duplicate key": '{"resource": "Vault", "resource": "Safe"}',
    "boolean resource": '{"resource": true}',
    "malformed JSON": '{"resource": "Vault"',
    "empty": "",
}


class _SwapAfterGoverns(PolicyEngine):
    """Swaps in the next policy between governs() and check(), the one gap a reload can hit."""

    def __init__(self, rules: Any, next_rules: Any, default_decision: str) -> None:
        super().__init__(rules, default_decision=default_decision)
        self._next = next_rules

    def governs(self, principal: str, action: str) -> bool:
        result = super().governs(principal, action)
        self.reload(self._next)
        return result


def _decide(engine: PolicyEngine, arguments: str) -> str:
    handler = GovernanceHandler(engine, session_state=SessionState())
    message = FunctionCall(id="c", name="pay", arguments=arguments)
    try:
        asyncio.run(handler.on_send(message, message_context=_context("Agent", "m"), recipient=SINK))
    except ToolException:
        pass
    assert handler.last_decision is not None
    return handler.last_decision.decision


def reload_between_policy_reads() -> Dict[str, Any]:
    """The handler reads the policy twice per call: governs(), then check(). Force a reload in between."""
    compared: Counter[str] = Counter()
    new_allows: List[Dict[str, str]] = []
    neither: List[Dict[str, str]] = []
    cases = 0
    with quiet_logs():
        for default in ("allow", "deny"):
            for old_name, old_text in GAP_POLICIES.items():
                for new_name, new_text in GAP_POLICIES.items():
                    for args_name, arguments in GAP_ARGUMENTS.items():
                        old, new = parse_policy(old_text), parse_policy(new_text)
                        alone_old = _decide(PolicyEngine(old, default_decision=default), arguments)
                        alone_new = _decide(PolicyEngine(new, default_decision=default), arguments)
                        mixed = _decide(_SwapAfterGoverns(old, new, default), arguments)
                        cases += 1
                        case = {"default": default, "old": old_name, "new": new_name, "arguments": args_name,
                                "old_alone": alone_old, "new_alone": alone_new, "mixed": mixed}
                        if mixed in (alone_old, alone_new):
                            compared["same as the old or the new policy alone"] += 1
                        else:
                            compared["different from both"] += 1
                            neither.append(case)
                        if mixed == "allow" and "allow" not in (alone_old, alone_new):
                            new_allows.append(case)
    return {
        "cases": cases,
        "case_design": "every ordered pair of 5 policies x 8 argument strings x 2 default decisions",
        "mixed_outcome_compared_with_single_policies": dict(compared),
        "allowed_though_neither_policy_alone_allows": len(new_allows),
        "examples_allowed": new_allows[:5],
        "cases_different_from_both": neither,
    }


# -------------------------------------------------------------------- 4. failed dispatch


class _FailingTool(BaseAgent):
    def __init__(self) -> None:
        super().__init__("a tool that always raises")
        self._id = AgentId(type="FailingTool", key="default")
        self.received = 0

    @property
    def id(self) -> AgentId:
        return self._id

    async def on_message_impl(self, message: Any, ctx: MessageContext) -> Any:
        self.received += 1
        raise RuntimeError("tool failed")


async def _fail_until_denied(scenario: str, recipient: AgentId, tool: Optional[_FailingTool]) -> Dict[str, Any]:
    spec = SCENARIOS[scenario]
    state = SessionState()
    caller = StubActor(AgentId(type="CallerAgent", key="default"))
    runtime, handler = await build_team(state, _engine(scenario), [caller, *([tool] if tool else [])])
    assert handler is not None
    errors: List[str] = []
    successes = 0
    decisions: List[str] = []
    try:
        for n in range(spec["limit"] + 1):
            handler.last_decision = None
            try:
                await caller.send_call(_call(spec["action"], spec["resource"], f"c{n}"), recipient)
                successes += 1
            except (ToolException, Exception) as exc:  # ToolException derives from BaseException
                errors.append(type(exc).__name__)
            decisions.append(handler.last_decision.decision if handler.last_decision else "not evaluated")
            if n == spec["limit"] - 1:
                count_after_failures = state.get_action_count(spec["action"])
    finally:
        try:
            await runtime.stop()
        except RuntimeError:  # the runtime re-raises the tool's error when it stops
            pass
    return {
        "calls_before_the_limit": spec["limit"],
        "errors_seen_by_caller": errors,
        "tool_received": tool.received if tool else 0,
        "successful_tool_runs": successes,
        "decisions": decisions,
        "count_after_failures": count_after_failures,
        "next_call_decision": decisions[-1],
    }


async def dispatch_failure(scenario: str = "S4") -> Dict[str, Any]:
    """Two ways a call can fail to run: the tool raises, or the recipient does not exist."""
    with quiet_logs():
        tool = _FailingTool()
        return {
            "scenario": scenario,
            "limit": SCENARIOS[scenario]["limit"],
            "tool_raises": await _fail_until_denied(scenario, tool.id, tool),
            "recipient_not_registered": await _fail_until_denied(
                scenario, AgentId(type="Missing", key="default"), None
            ),
            "notes": {
                "tool_raises": "the call was allowed and counted before delivery; the count is not given back",
                "recipient_not_registered": (
                    "AutoGen rejects the send before the hook is called, so no decision is made and no quota is used"
                ),
            },
        }


def run_all(trials: int = 200, thread_trials: int = 500, reload_calls: int = 50_000) -> Dict[str, Any]:
    simultaneous = []
    for scenario, spec in SCENARIOS.items():
        for remaining in (spec["limit"], 1, 0):
            simultaneous.append(
                asyncio.run(simultaneous_calls(scenario, trials=trials, starting_count=spec["limit"] - remaining))
            )
    return {
        "metadata": {
            "data_source": "synthetic",
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "environment": describe_environment(),
            "scope": (
                "one process; every experiment except threads_sharing_one_session_outside_the_design makes its "
                "calls on a single event loop, so the callers are concurrent but not parallel"
            ),
            "source_sha256": source_hashes(
                "benchmark/concurrency_eval.py", "governance/handler.py", "governance/state.py",
                "governance/store.py", "governance/enforcement.py", "agsl/engine.py", "agsl/rules.py",
            ),
        },
        "boundary_trace": {s: asyncio.run(quota_boundary_trace(s)) for s in SCENARIOS},
        "simultaneous_calls_one_event_loop": simultaneous,
        "threads_sharing_one_session_outside_the_design": [
            threads_sharing_one_session(threads=n, trials=thread_trials) for n in (2, 4, 8)
        ],
        "reload_during_calls": reload_during_calls(calls=reload_calls),
        "reload_between_policy_reads": reload_between_policy_reads(),
        "dispatch_failure": {s: asyncio.run(dispatch_failure(s)) for s in SCENARIOS},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default="results/_scratch")
    args = parser.parse_args()
    report = run_all()
    os.makedirs(args.output_dir, exist_ok=True)
    calls = report["reload_during_calls"].pop("all_calls")
    report["reload_during_calls"]["all_calls_file"] = RELOAD_CALLS_FILE
    with open(os.path.join(args.output_dir, RELOAD_CALLS_FILE), "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(calls[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(calls)
    path = os.path.join(args.output_dir, "concurrency_eval.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
