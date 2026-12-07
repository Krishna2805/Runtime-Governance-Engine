from __future__ import annotations

import asyncio
import datetime
import json
import statistics
import time
from typing import Any, Dict, List
from unittest.mock import MagicMock

import cedarpy
import regopy
from autogen_core import AgentId, FunctionCall, MessageContext
from autogen_core.tool_agent import ToolException

from agsl.engine import PolicyEngine
from agsl.parser import parse_policy
from governance.handler import GovernanceHandler
from governance.state import SessionState
import logging
from shared.models import PolicyQuery, make_default_context
from benchmark.policy_comparison import AGSL_POLICIES, CEDAR_POLICIES, REGO_POLICIES, _percentiles


async def run_isolated_benchmark(iterations: int = 10_000, warmup: int = 500) -> Dict[str, Any]:
    logging.getLogger("governance.handler").setLevel(logging.CRITICAL)
    scenarios = ["S1", "S2", "S3", "S4"]
    results = {
        "AGSL": {},
        "Cedar_preparsed": {},
        "Cedar_percall": {},
        "Rego": {},
    }

    sink_id = AgentId(type="sink", key="default")

    for sc in scenarios:
        agsl_text = AGSL_POLICIES[sc]
        cedar_text = CEDAR_POLICIES[sc]
        rego_text = REGO_POLICIES[sc]

        agsl_rules = parse_policy(agsl_text)
        agsl_engine = PolicyEngine(agsl_rules)
        cedar_preparsed = cedarpy.PolicySet.from_str(cedar_text)
        rego_interp = regopy.Interpreter()
        rego_interp.add_module(f"{sc.lower()}.rego", rego_text)

        ss = SessionState()
        time_prov = None

        if sc == "S1":
            q_agent, q_act, q_res, q_args = "SupportAgent", "issueRefund", "ANY", json.dumps({"resource": "ANY"})
            cedar_req = {"principal": f'Agent::"{q_agent}"', "action": f'Action::"{q_act}"', "resource": f'Resource::"{q_res}"', "context": {}}
            rego_input = {"agent_id": q_agent, "action": q_act, "resource": q_res, "context": {}}
            agsl_ctx = make_default_context()
        elif sc == "S2":
            q_agent, q_act, q_res, q_args = "ManagerAgent", "approveBudget", "Claim123", json.dumps({"resource": "Claim123"})
            cedar_req = {"principal": f'Agent::"{q_agent}"', "action": f'Action::"{q_act}"', "resource": f'Resource::"{q_res}"', "context": {"hour": 10}}
            rego_input = {"agent_id": q_agent, "action": q_act, "resource": q_res, "context": {"hour": 10}}
            agsl_ctx = make_default_context()
            t_fixed = datetime.datetime(2026, 6, 15, 10, 0, 0, tzinfo=datetime.timezone.utc)
            agsl_ctx["timestamp"] = t_fixed
            time_prov = lambda: t_fixed
        elif sc == "S3":
            q_agent, q_act, q_res, q_args = "FinanceAgent", "transferFunds", "AccountB", json.dumps({"resource": "AccountB"})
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
            ss.increment_action("delegateTask")
            ss.increment_action("delegateTask")

        handler = GovernanceHandler(agsl_engine, session_state=ss, time_provider=time_prov)
        agsl_query = PolicyQuery(agent_id=q_agent, action=q_act, resource=q_res, context=agsl_ctx)
        rego_json_str = json.dumps(rego_input)
        msg_ctx = MessageContext(
            sender=AgentId(type=q_agent, key="k"),
            topic_id=None,
            is_rpc=True,
            cancellation_token=MagicMock(),
            message_id=f"msg_{sc}",
        )
        fn_call = FunctionCall(id=f"call_{sc}", name=q_act, arguments=q_args)

        # ----------------------------------------------------
        # 1. AGSL Isolated Run (engine.check & handler.on_send)
        # ----------------------------------------------------
        for _ in range(warmup):
            agsl_engine.check(agsl_query)
            try:
                await handler.on_send(fn_call, message_context=msg_ctx, recipient=sink_id)
            except ToolException:
                pass

        agsl_eng_lats = []
        agsl_hand_lats = []
        for _ in range(iterations):
            t0 = time.perf_counter_ns()
            res = agsl_engine.check(agsl_query)
            t1 = time.perf_counter_ns()
            agsl_eng_lats.append((t1 - t0) / 1000.0)

            t0 = time.perf_counter_ns()
            try:
                await handler.on_send(fn_call, message_context=msg_ctx, recipient=sink_id)
            except ToolException:
                pass
            t1 = time.perf_counter_ns()
            agsl_hand_lats.append((t1 - t0) / 1000.0)

        results["AGSL"][sc] = {
            "engine": _percentiles(agsl_eng_lats),
            "handler": _percentiles(agsl_hand_lats),
        }

        # ----------------------------------------------------
        # 2. Cedar Isolated Run (pre-parsed and per-call parse)
        # ----------------------------------------------------
        for _ in range(warmup):
            cedarpy.is_authorized(cedar_req, cedar_preparsed, entities=[])
            cedarpy.is_authorized(cedar_req, cedar_text, entities=[])

        cedar_pre_lats = []
        cedar_per_lats = []
        for _ in range(iterations):
            t0 = time.perf_counter_ns()
            cedarpy.is_authorized(cedar_req, cedar_preparsed, entities=[])
            t1 = time.perf_counter_ns()
            cedar_pre_lats.append((t1 - t0) / 1000.0)

            t0 = time.perf_counter_ns()
            cedarpy.is_authorized(cedar_req, cedar_text, entities=[])
            t1 = time.perf_counter_ns()
            cedar_per_lats.append((t1 - t0) / 1000.0)

        results["Cedar_preparsed"][sc] = _percentiles(cedar_pre_lats)
        results["Cedar_percall"][sc] = _percentiles(cedar_per_lats)

        # ----------------------------------------------------
        # 3. Rego Isolated Run (query only)
        # ----------------------------------------------------
        for _ in range(warmup):
            rego_interp.set_input_term(rego_json_str)
            rego_interp.query("data.authz.allow")

        rego_lats = []
        for _ in range(iterations):
            t0 = time.perf_counter_ns()
            rego_interp.set_input_term(rego_json_str)
            rego_interp.query("data.authz.allow")
            t1 = time.perf_counter_ns()
            rego_lats.append((t1 - t0) / 1000.0)

        results["Rego"][sc] = _percentiles(rego_lats)

    return results


if __name__ == "__main__":
    t0 = time.perf_counter()
    data = asyncio.run(run_isolated_benchmark(iterations=10_000, warmup=500))
    dur = time.perf_counter() - t0
    print(f"Isolated benchmark finished in {dur:.2f}s\n")

    print(json.dumps(data, indent=2))
