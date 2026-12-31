from __future__ import annotations

import asyncio
import datetime
import json
import logging
import os
import random
import statistics
import time
from collections import Counter
from typing import Any, Dict, List

import cedarpy
import regopy
import lark
from autogen_core import AgentId, CancellationToken, FunctionCall, MessageContext
from autogen_core.tool_agent import ToolException

from agsl.engine import PolicyEngine
from agsl.parser import parse_policy
from benchmark.environment import describe_environment, pin_to_cpu, source_hashes
from benchmark.microbenchmarks import audit_log
from governance.handler import GovernanceHandler
from governance.state import SessionState
from shared.models import PolicyQuery, make_default_context
from benchmark.grid_differential import run_grid_s1, run_grid_s2, run_grid_s3, run_grid_s4

logger = logging.getLogger(__name__)


def _percentiles(values: List[float]) -> Dict[str, float]:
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


def _count_loc(text: str) -> int:
    return sum(1 for line in text.strip().splitlines() if line.strip() and not line.strip().startswith(("#", "//")))


# ==============================================================================
# Policies for S1, S2, S3, S4
# ==============================================================================

AGSL_POLICIES = {
    "S1": """
RULE RBAC-1 : SupportAgent cannot issueRefund ON ANY -> deny ;
RULE RBAC-2 : BillingAgent cannot blacklistCustomer ON ANY -> deny ;
""",
    "S2": """
RULE TEMPORAL-101 : EVERYONE cannot approveBudget ON Claim123 -> deny WHEN TIME BEFORE 09:00 ;
RULE TEMPORAL-102 : EVERYONE cannot approveBudget ON Claim123 -> deny WHEN TIME AFTER 17:00 ;
""",
    "S3": """
RULE APPROVAL-101 : FinanceAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;
RULE APPROVAL-102 : TreasuryAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;
RULE APPROVAL-103 : FinanceAgent must transferFunds ON AccountC -> escalate UNLESS APPROVED BY CFOAgent ;
""",
    "S4": """
RULE DELEG-101 : EVERYONE cannot delegateTask ON ANY -> deny WHEN delegateTask COUNT >= 3 ;
""",
}

CEDAR_POLICIES = {
    "S1": """
forbid(principal == Agent::"SupportAgent", action == Action::"issueRefund", resource);
forbid(principal == Agent::"BillingAgent", action == Action::"blacklistCustomer", resource);
permit(principal, action, resource);
""",
    "S2": """
forbid(principal, action == Action::"approveBudget", resource == Resource::"Claim123")
when { context.hour < 9 || context.hour >= 17 };
permit(principal, action, resource);
""",
    "S3": """
forbid(principal == Agent::"FinanceAgent", action == Action::"transferFunds", resource)
when { resource == Resource::"AccountB" || resource == Resource::"ANY" }
unless { context.approved_by_supervisor == true };
forbid(principal == Agent::"TreasuryAgent", action == Action::"transferFunds", resource)
when { resource == Resource::"AccountB" || resource == Resource::"ANY" }
unless { context.approved_by_supervisor == true };
forbid(principal == Agent::"FinanceAgent", action == Action::"transferFunds", resource)
when { resource == Resource::"AccountC" || resource == Resource::"ANY" }
unless { context.approved_by_cfo == true };
permit(principal, action, resource);
""",
    "S4": """
forbid(principal, action == Action::"delegateTask", resource)
when { context.delegateTask_count >= 3 };
permit(principal, action, resource);
""",
}

REGO_POLICIES = {
    "S1": """
package authz
default allow = true

deny {
    input.agent_id == "SupportAgent"
    input.action == "issueRefund"
}
deny {
    input.agent_id == "BillingAgent"
    input.action == "blacklistCustomer"
}
allow = false { deny }
""",
    "S2": """
package authz
default allow = true

deny {
    input.action == "approveBudget"
    input.resource == "Claim123"
    input.context.hour < 9
}
deny {
    input.action == "approveBudget"
    input.resource == "Claim123"
    input.context.hour >= 17
}
allow = false { deny }
""",
    "S3": """
package authz
import future.keywords.in
default allow = true
default escalate = false

escalate {
    input.agent_id == "FinanceAgent"
    input.action == "transferFunds"
    input.resource in ["AccountB", "ANY"]
    not input.context.approval_state.SupervisorAgent
}
escalate {
    input.agent_id == "TreasuryAgent"
    input.action == "transferFunds"
    input.resource in ["AccountB", "ANY"]
    not input.context.approval_state.SupervisorAgent
}
escalate {
    input.agent_id == "FinanceAgent"
    input.action == "transferFunds"
    input.resource in ["AccountC", "ANY"]
    not input.context.approval_state.CFOAgent
}
allow = false { escalate }
""",
    "S4": """
package authz
default allow = true

deny {
    input.action == "delegateTask"
    input.context.action_counts.delegateTask >= 3
}
allow = false { deny }
""",
}

TIMED_SPANS = {
    "Cedar (per-call parse)": {
        "span": "cedarpy.is_authorized(req, policy_text, entities=[])",
        "description": "Full authorization evaluation including per-invocation Cedar policy syntax parsing and AST construction.",
    },
    "Cedar (pre-parsed PolicySet)": {
        "span": "cedarpy.is_authorized(req, parsed_policyset, entities=[])",
        "description": "In-memory authorization evaluation against a pre-parsed cedarpy.PolicySet instance.",
    },
    "Rego (query only)": {
        "span": "rego_interp.set_input_term(json_str) ; rego_interp.query('data.authz.allow')",
        "description": "In-memory Rego evaluation loading JSON input term into pre-compiled module and querying allow rule.",
    },
    "AGSL (engine.check)": {
        "span": "agsl_engine.check(query)",
        "description": "In-memory candidate indexing and AST rule matching alone.",
    },
    "AGSL (handler.on_send)": {
        "span": "await agsl_handler.on_send(msg, message_context=ctx, recipient=sink)",
        "description": "Complete AutoGen intervention handler execution: SessionState read, argument JSON extraction, context building, engine evaluation, and enforcement.",
    },
}


def verify_grid_correctness() -> Dict[str, Any]:
    cedar_ps = {sc: cedarpy.PolicySet.from_str(text) for sc, text in CEDAR_POLICIES.items()}
    rego_interps = {}
    for sc, text in REGO_POLICIES.items():
        interp = regopy.Interpreter()
        interp.add_module(f"{sc.lower()}.rego", text)
        rego_interps[sc] = interp

    results: Dict[str, Any] = {
        "S1": {"total": 0, "agsl_disagreements": 0, "cedar_disagreements": 0, "rego_disagreements": 0},
        "S2": {"total": 0, "agsl_disagreements": 0, "cedar_disagreements": 0, "rego_disagreements": 0},
        "S3": {"total": 0, "agsl_disagreements": 0, "cedar_disagreements": 0, "rego_disagreements": 0},
        "S4": {"total": 0, "agsl_disagreements": 0, "cedar_disagreements": 0, "rego_disagreements": 0},
        "total_disagreements": 0,
    }

    agsl_engines = {sc: PolicyEngine(parse_policy(text)) for sc, text in AGSL_POLICIES.items()}

    def check_agsl(sc: str, agent: str, action: str, resource: str, expected: str, **context: Any) -> None:
        """The AGSL policies of this harness, which are not the same text as the files in policies/v2."""
        query = PolicyQuery(agent_id=agent, action=action, resource=resource, context=make_default_context(**context))
        if agsl_engines[sc].check(query).decision != expected:
            results[sc]["agsl_disagreements"] += 1

    # S1
    for item in run_grid_s1():
        results["S1"]["total"] += 1
        p, a, exp = item["principal"], item["action"], item["expected_decision"]
        check_agsl("S1", p, a, "ANY", exp)
        req = {"principal": f'Agent::"{p}"', "action": f'Action::"{a}"', "resource": 'Resource::"ANY"', "context": {}}
        res_c = cedarpy.is_authorized(req, cedar_ps["S1"], entities=[])
        c_dec = "deny" if str(res_c.decision) == "Decision.Deny" else "allow"
        if c_dec != exp:
            results["S1"]["cedar_disagreements"] += 1

        rego_interps["S1"].set_input_term(json.dumps({"agent_id": p, "action": a, "resource": "ANY", "context": {}}))
        out_r = rego_interps["S1"].query("data.authz.allow")
        r_dec = "allow" if "true" in str(out_r) else "deny"
        if r_dec != exp:
            results["S1"]["rego_disagreements"] += 1

    # S2
    for item in run_grid_s2():
        results["S2"]["total"] += 1
        hour = int(item["time"].split(":")[0])
        exp = item["expected_decision"]
        clock = datetime.datetime.combine(
            datetime.date(2026, 6, 15), datetime.time.fromisoformat(item["time"]), tzinfo=datetime.timezone.utc
        )
        check_agsl("S2", "ManagerAgent", "approveBudget", "Claim123", exp, timestamp=clock)
        req = {"principal": 'Agent::"ManagerAgent"', "action": 'Action::"approveBudget"', "resource": 'Resource::"Claim123"', "context": {"hour": hour}}
        res_c = cedarpy.is_authorized(req, cedar_ps["S2"], entities=[])
        c_dec = "deny" if str(res_c.decision) == "Decision.Deny" else "allow"
        if c_dec != exp:
            results["S2"]["cedar_disagreements"] += 1

        rego_interps["S2"].set_input_term(json.dumps({"agent_id": "ManagerAgent", "action": "approveBudget", "resource": "Claim123", "context": {"hour": hour}}))
        out_r = rego_interps["S2"].query("data.authz.allow")
        r_dec = "allow" if "true" in str(out_r) else "deny"
        if r_dec != exp:
            results["S2"]["rego_disagreements"] += 1

    # S3
    for item in run_grid_s3():
        results["S3"]["total"] += 1
        p, r, exp = item["principal"], item["resource"], item["expected_decision"]
        app_label = item.get("approval_label", "none")
        sup_appr = app_label in ("Supervisor", "both")
        cfo_appr = app_label in ("CFO", "both")
        exp_bool = (exp == "allow")
        check_agsl("S3", p, "transferFunds", r, exp, approval_state={"SupervisorAgent": sup_appr, "CFOAgent": cfo_appr})

        req = {
            "principal": f'Agent::"{p}"',
            "action": 'Action::"transferFunds"',
            "resource": f'Resource::"{r}"',
            "context": {"approved_by_supervisor": sup_appr, "approved_by_cfo": cfo_appr},
        }
        res_c = cedarpy.is_authorized(req, cedar_ps["S3"], entities=[])
        c_allow = (str(res_c.decision) == "Decision.Allow")
        if c_allow != exp_bool:
            results["S3"]["cedar_disagreements"] += 1

        rego_interps["S3"].set_input_term(json.dumps({
            "agent_id": p, "action": "transferFunds", "resource": r,
            "context": {"approval_state": {"SupervisorAgent": sup_appr, "CFOAgent": cfo_appr}},
        }))
        out_r = rego_interps["S3"].query("data.authz.allow")
        r_allow = ("true" in str(out_r))
        if r_allow != exp_bool:
            results["S3"]["rego_disagreements"] += 1

    # S4
    for item in run_grid_s4():
        results["S4"]["total"] += 1
        cnt = item["prior_count"]
        exp = item["expected_decision"]
        check_agsl("S4", "ContractorAgent", "delegateTask", "Task1", exp, action_counts={"delegateTask": cnt})

        req = {"principal": 'Agent::"ContractorAgent"', "action": 'Action::"delegateTask"', "resource": 'Resource::"Task1"', "context": {"delegateTask_count": cnt}}
        res_c = cedarpy.is_authorized(req, cedar_ps["S4"], entities=[])
        c_dec = "deny" if str(res_c.decision) == "Decision.Deny" else "allow"
        if c_dec != exp:
            results["S4"]["cedar_disagreements"] += 1

        rego_interps["S4"].set_input_term(json.dumps({
            "agent_id": "ContractorAgent", "action": "delegateTask", "resource": "Task1",
            "context": {"action_counts": {"delegateTask": cnt}},
        }))
        out_r = rego_interps["S4"].query("data.authz.allow")
        r_dec = "allow" if "true" in str(out_r) else "deny"
        if r_dec != exp:
            results["S4"]["rego_disagreements"] += 1

    tot_disagreements = sum(
        results[sc][f"{engine}_disagreements"] for sc in AGSL_POLICIES for engine in ("agsl", "cedar", "rego")
    )
    results["total_disagreements"] = tot_disagreements
    if tot_disagreements > 0:
        raise ValueError(f"STOP RULE VIOLATION: AGSL/Cedar/Rego grid disagreements detected: {results}")

    return results


async def run_single_process_trial(iterations: int = 10_000, warmup: int = 500) -> Dict[str, Any]:
    with audit_log("output_suppressed"):
        return await _run_trial(iterations, warmup)


async def _run_trial(iterations: int, warmup: int) -> Dict[str, Any]:
    scenarios = ["S1", "S2", "S3", "S4"]
    trial_data: Dict[str, Any] = {}

    sink_id = AgentId(type="sink", key="sink")

    for sc in scenarios:
        agsl_text = AGSL_POLICIES[sc]
        cedar_text = CEDAR_POLICIES[sc]
        rego_text = REGO_POLICIES[sc]

        agsl_engine = PolicyEngine(parse_policy(agsl_text))
        cedar_preparsed = cedarpy.PolicySet.from_str(cedar_text)

        rego_interp = regopy.Interpreter()
        rego_interp.add_module(f"{sc.lower()}.rego", rego_text)

        ss = SessionState()
        time_prov = None

        if sc == "S1":
            q_agent, q_act, q_res, q_args = "SupportAgent", "issueRefund", "ANY", json.dumps({"resource": "ANY", "amount": 50})
            cedar_req = {"principal": f'Agent::"{q_agent}"', "action": f'Action::"{q_act}"', "resource": f'Resource::"{q_res}"', "context": {}}
            rego_input = {"agent_id": q_agent, "action": q_act, "resource": q_res, "context": {}}
            agsl_ctx = make_default_context()
        elif sc == "S2":
            q_agent, q_act, q_res, q_args = "ManagerAgent", "approveBudget", "Claim123", json.dumps({"resource": "Claim123", "amount": 1000})
            cedar_req = {"principal": f'Agent::"{q_agent}"', "action": f'Action::"{q_act}"', "resource": f'Resource::"{q_res}"', "context": {"hour": 10}}
            rego_input = {"agent_id": q_agent, "action": q_act, "resource": q_res, "context": {"hour": 10}}
            agsl_ctx = make_default_context()
            agsl_ctx["timestamp"] = datetime.datetime(2026, 6, 15, 10, 0, tzinfo=datetime.timezone.utc)
            time_prov = lambda: datetime.datetime(2026, 6, 15, 10, 0, tzinfo=datetime.timezone.utc)
        elif sc == "S3":
            q_agent, q_act, q_res, q_args = "FinanceAgent", "transferFunds", "AccountB", json.dumps({"resource": "AccountB", "amount": 5000})
            cedar_req = {"principal": f'Agent::"{q_agent}"', "action": f'Action::"{q_act}"', "resource": f'Resource::"{q_res}"', "context": {"approved_by_supervisor": True, "approved_by_cfo": False}}
            rego_input = {"agent_id": q_agent, "action": q_act, "resource": q_res, "context": {"approval_state": {"SupervisorAgent": True, "CFOAgent": False}}}
            agsl_ctx = make_default_context()
            agsl_ctx["approval_state"] = {"SupervisorAgent": True, "CFOAgent": False}
            ss.set_approval("SupervisorAgent", True)
        elif sc == "S4":
            q_agent, q_act, q_res, q_args = "ContractorAgent", "delegateTask", "Task1", json.dumps({"resource": "Task1", "depth": 1})
            cedar_req = {"principal": f'Agent::"{q_agent}"', "action": f'Action::"{q_act}"', "resource": f'Resource::"{q_res}"', "context": {"delegateTask_count": 2}}
            rego_input = {"agent_id": q_agent, "action": q_act, "resource": q_res, "context": {"action_counts": {"delegateTask": 2}}}
            agsl_ctx = make_default_context()
            agsl_ctx["action_counts"] = {"delegateTask": 2}

        def prepare_session() -> None:
            """Every hook call must see the same state. An allowed delegation uses up S4's last one."""
            if sc == "S4":
                ss.reset()
                ss.increment_action("delegateTask")
                ss.increment_action("delegateTask")

        prepare_session()
        handler = GovernanceHandler(agsl_engine, session_state=ss, time_provider=time_prov)
        agsl_query = PolicyQuery(agent_id=q_agent, action=q_act, resource=q_res, context=agsl_ctx)
        rego_json_str = json.dumps(rego_input)
        msg_ctx = MessageContext(
            sender=AgentId(type=q_agent, key="k"),
            topic_id=None,
            is_rpc=True,
            cancellation_token=CancellationToken(),
            message_id=f"msg_{sc}",
        )
        fn_call = FunctionCall(id=f"call_{sc}", name=q_act, arguments=q_args)

        # Checked pass on the exact timed input to verify every engine returns expected decision
        expected_dec = "deny" if sc == "S1" else "allow"

        agsl_checked = agsl_engine.check(agsl_query).decision
        assert agsl_checked == expected_dec, f"AGSL {sc} decision {agsl_checked} != expected {expected_dec}"

        cedar_pre_res = cedarpy.is_authorized(cedar_req, cedar_preparsed, entities=[])
        cedar_checked = "deny" if str(cedar_pre_res.decision) == "Decision.Deny" else "allow"
        assert cedar_checked == expected_dec, f"Cedar {sc} decision {cedar_checked} != expected {expected_dec}"

        rego_interp.set_input_term(rego_json_str)
        rego_res = rego_interp.query("data.authz.allow")
        rego_checked = "allow" if "true" in str(rego_res) else "deny"
        assert rego_checked == expected_dec, f"Rego {sc} decision {rego_checked} != expected {expected_dec}"

        try:
            await handler.on_send(fn_call, message_context=msg_ctx, recipient=sink_id)
            handler_checked = "allow"
        except ToolException:
            handler_checked = "deny"
        assert handler_checked == expected_dec, f"Handler {sc} decision {handler_checked} != expected {expected_dec}"

        # Warmup (discarded)
        for _ in range(warmup):
            agsl_engine.check(agsl_query)
            prepare_session()
            try:
                await handler.on_send(fn_call, message_context=msg_ctx, recipient=sink_id)
            except ToolException:
                pass
            cedarpy.is_authorized(cedar_req, cedar_text, entities=[])
            cedarpy.is_authorized(cedar_req, cedar_preparsed, entities=[])
            rego_interp.set_input_term(rego_json_str)
            rego_interp.query("data.authz.allow")

        # Measured iterations with randomized engine order per iteration
        latencies: Dict[str, List[float]] = {
            "AGSL (engine.check)": [],
            "AGSL (handler.on_send)": [],
            "Cedar (per-call parse)": [],
            "Cedar (pre-parsed)": [],
            "Rego (query only)": [],
        }

        engine_keys = list(latencies.keys())
        decisions: Dict[str, Counter[str]] = {k: Counter() for k in engine_keys}

        for _ in range(iterations):
            random.shuffle(engine_keys)
            for k in engine_keys:
                if k == "AGSL (engine.check)":
                    t0 = time.perf_counter_ns()
                    res = agsl_engine.check(agsl_query)
                    t1 = time.perf_counter_ns()
                    decisions[k][res.decision] += 1
                    latencies[k].append((t1 - t0) / 1000.0)
                elif k == "AGSL (handler.on_send)":
                    prepare_session()
                    t0 = time.perf_counter_ns()
                    try:
                        await handler.on_send(fn_call, message_context=msg_ctx, recipient=sink_id)
                    except ToolException:
                        pass
                    t1 = time.perf_counter_ns()
                    assert handler.last_decision is not None
                    decisions[k][handler.last_decision.decision] += 1
                    latencies[k].append((t1 - t0) / 1000.0)
                elif k == "Cedar (per-call parse)":
                    t0 = time.perf_counter_ns()
                    res = cedarpy.is_authorized(cedar_req, cedar_text, entities=[])
                    t1 = time.perf_counter_ns()
                    decisions[k]["allow" if res.allowed else "deny"] += 1
                    latencies[k].append((t1 - t0) / 1000.0)
                elif k == "Cedar (pre-parsed)":
                    t0 = time.perf_counter_ns()
                    res = cedarpy.is_authorized(cedar_req, cedar_preparsed, entities=[])
                    t1 = time.perf_counter_ns()
                    decisions[k]["allow" if res.allowed else "deny"] += 1
                    latencies[k].append((t1 - t0) / 1000.0)
                elif k == "Rego (query only)":
                    t0 = time.perf_counter_ns()
                    rego_interp.set_input_term(rego_json_str)
                    res = rego_interp.query("data.authz.allow")
                    t1 = time.perf_counter_ns()
                    decisions[k]["allow" if "true" in str(res) else "deny"] += 1
                    latencies[k].append((t1 - t0) / 1000.0)

        trial_data[sc] = {
            "policy_loc": {
                "AGSL": _count_loc(agsl_text),
                "Cedar": _count_loc(cedar_text),
                "Rego": _count_loc(rego_text),
            },
            "latencies_us": {k: _percentiles(vals) for k, vals in latencies.items()},
            "decisions": {k: dict(c) for k, c in decisions.items()},
        }

    return trial_data


def run_comparative_eval(
    iterations: int = 10_000,
    warmup: int = 500,
    runs: int = 5,
) -> Dict[str, Any]:
    environment = describe_environment()
    print("Verifying policy correctness across all scenario grids (S1-S4)...")
    grid_correctness = verify_grid_correctness()
    print("Grid correctness verified: 0 disagreements across Cedar, Rego, and AGSL.")

    print(f"Executing {runs} runs in this process (iterations={iterations}, warmup={warmup})...")
    runs_results: List[Dict[str, Any]] = []

    for run_i in range(runs):
        print(f"  Run {run_i + 1}/{runs}...")
        t_start = time.perf_counter()
        run_data = asyncio.run(run_single_process_trial(iterations=iterations, warmup=warmup))
        dur = time.perf_counter() - t_start
        print(f"  Run {run_i + 1} completed in {dur:.2f}s")
        runs_results.append(run_data)

    scenarios = ["S1", "S2", "S3", "S4"]
    engine_names = [
        "AGSL (engine.check)",
        "AGSL (handler.on_send)",
        "Cedar (per-call parse)",
        "Cedar (pre-parsed)",
        "Rego (query only)",
    ]

    aggregate_scenarios: Dict[str, Any] = {}

    for sc in scenarios:
        ploc = runs_results[0][sc]["policy_loc"]
        engine_stats: Dict[str, Any] = {}

        for eng in engine_names:
            p50_list = [run[sc]["latencies_us"][eng]["p50"] for run in runs_results]
            p95_list = [run[sc]["latencies_us"][eng]["p95"] for run in runs_results]
            p99_list = [run[sc]["latencies_us"][eng]["p99"] for run in runs_results]

            engine_stats[eng] = {
                "median_p50_us": round(statistics.median(p50_list), 4),
                "spread_p50_us": {
                    "min": round(min(p50_list), 4),
                    "max": round(max(p50_list), 4),
                    "range": round(max(p50_list) - min(p50_list), 4),
                },
                "median_p95_us": round(statistics.median(p95_list), 4),
                "spread_p95_us": {
                    "min": round(min(p95_list), 4),
                    "max": round(max(p95_list), 4),
                    "range": round(max(p95_list) - min(p95_list), 4),
                },
                "median_p99_us": round(statistics.median(p99_list), 4),
            }

        base = engine_stats["AGSL (engine.check)"]["median_p50_us"]
        aggregate_scenarios[sc] = {
            "policy_loc": ploc,
            "decisions_all_runs": {
                eng: dict(sum((Counter(run[sc]["decisions"][eng]) for run in runs_results), Counter()))
                for eng in engine_names
            },
            "latency_us": engine_stats,
            "times_agsl_engine": {k: round(v["median_p50_us"] / base, 2) for k, v in engine_stats.items()},
        }

    return {
        "metadata": {
            "data_source": "synthetic",
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "environment": environment,
            "iterations_per_run": iterations,
            "warmup_discarded": warmup,
            "runs_in_one_process": runs,
            "order": "one call per engine in each iteration, engine order shuffled every iteration",
            "audit_logging": "output suppressed (logging.disable); the hook still builds each audit record",
            "engine_inputs": (
                "Cedar and Rego receive ready-made inputs with the counter, approvals and hour filled in; building "
                "them is not timed. Rego's time includes loading the JSON input. deployment_comparison.py times "
                "all engines behind the hook, adapter included."
            ),
            "ratio_definition": "times_agsl_engine = median of the per-run p50 divided by that of AGSL (engine.check)",
            "source_sha256": source_hashes(
                "benchmark/policy_comparison.py", "benchmark/grid_differential.py", "agsl/engine.py", "agsl/rules.py",
                "governance/handler.py", "governance/state.py",
            ),
            "packages": {
                "cedarpy": getattr(cedarpy, "__version__", "4.12.2"),
                "regopy": getattr(regopy, "__version__", "1.5.2"),
                "lark": getattr(lark, "__version__", "1.2.2"),
            },
            "timed_spans": TIMED_SPANS,
        },
        "grid_correctness": grid_correctness,
        "scenarios": aggregate_scenarios,
        "runs_raw": runs_results,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Policy Engine Comparative Evaluation Runner")
    parser.add_argument("--output-dir", default="results/_scratch", help="Directory to save policy_comparison_eval.json")
    parser.add_argument("--iterations", type=int, default=10_000, help="Iterations per process run")
    parser.add_argument("--runs", type=int, default=5, help="Number of runs, all in this process")
    parser.add_argument("--cpu", type=int, help="pin the process to this logical CPU")
    args = parser.parse_args()
    if args.cpu is not None:
        pin_to_cpu(args.cpu)

    t0 = time.perf_counter()
    res = run_comparative_eval(iterations=args.iterations, warmup=500, runs=args.runs)
    dur = time.perf_counter() - t0

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "policy_comparison_eval.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nWrote comparative evaluation results to {out_path} in {dur:.2f}s")


if __name__ == "__main__":
    main()
