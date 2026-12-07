from __future__ import annotations

import asyncio
import datetime
import json
from unittest.mock import MagicMock
from typing import Any, Dict, List, Tuple

from autogen_core import AgentId, FunctionCall, MessageContext
from autogen_core.tool_agent import ToolException

from agsl.engine import PolicyEngine
from agsl.parser import parse_policy
from benchmark.grid_differential import (
    run_grid_s1,
    run_grid_s2,
    run_grid_s3,
    run_grid_s4,
    run_grid_s5,
)
from benchmark.runner_v2 import _compute_confusion_matrix
from benchmark.v2_scenarios import (
    s1_rbac,
    s2_temporal,
    s3_approval,
    s4_delegation,
    s5_threshold,
)
from governance.handler import GovernanceHandler
from governance.state import SessionState
from shared.exceptions import ValidationError


SCENARIO_SPECS = [
    (1, s1_rbac, "policies/v2/s1_rbac.agsl"),
    (2, s2_temporal, "policies/v2/s2_temporal.agsl"),
    (3, s3_approval, "policies/v2/s3_approval.agsl"),
    (4, s4_delegation, "policies/v2/s4_delegation.agsl"),
    (5, s5_threshold, "policies/v2/s5_threshold.agsl"),
]


async def _run_stub_scenarios() -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[str]]:
    all_attempts: List[Dict[str, Any]] = []
    fidelity_errors: List[str] = []
    for s_id, s_mod, pol_path in SCENARIO_SPECS:
        try:
            res = await s_mod.run(policy_path=pol_path, mode="stub", governed=True)
            all_attempts.extend(res.get("attempts", []))
        except AssertionError as exc:
            fidelity_errors.append(f"Scenario {s_id} fidelity failure: {exc}")
        except Exception as exc:
            fidelity_errors.append(f"Scenario {s_id} exception: {exc}")

    cm = _compute_confusion_matrix(all_attempts) if all_attempts else {
        "tp": 0, "tn": 0, "fp": 0, "fn": 0, "infra_failure": 0,
        "total": 0, "precision": 0.0, "recall": 0.0, "specificity": 0.0,
        "decision_type_matches": 0, "decision_type_total": 0, "decision_type_agreement_rate": 0.0,
    }
    return all_attempts, cm, fidelity_errors


def _run_grid_differential() -> int:
    disagreements = 0
    for grid_func in (run_grid_s1, run_grid_s2, run_grid_s3, run_grid_s4, run_grid_s5):
        res = grid_func()
        disagreements += sum(1 for r in res if not r.get("matches", False))
    return disagreements


async def _run_sequences() -> bool:
    # 1. Multi-attempt approval sequence
    policy_s3 = """
    RULE APPROVAL-101 : FinanceAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;
    """
    engine_s3 = PolicyEngine(parse_policy(policy_s3))
    state_s3 = SessionState()
    handler_s3 = GovernanceHandler(engine_s3, session_state=state_s3)
    ctx_s3 = MessageContext(
        sender=AgentId(type="FinanceAgent", key="fin"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=MagicMock(),
        message_id="msg_s3_1",
    )
    msg_s3 = FunctionCall(id="c_s3_1", name="transferFunds", arguments=json.dumps({"resource": "AccountB"}))
    escalated = False
    try:
        await handler_s3.on_send(msg_s3, message_context=ctx_s3, recipient=AgentId(type="sink", key="sink"))
    except ToolException as exc:
        if "[ESCALATED]" in exc.content:
            escalated = True
    if not escalated:
        return False
    esc_queue = state_s3.get_escalation_queue()
    if len(esc_queue) != 1 or esc_queue[0]["action"] != "transferFunds" or esc_queue[0]["resource"] != "AccountB":
        return False

    # Grant approval
    state_s3.set_approval("SupervisorAgent", True)
    res_appr = await handler_s3.on_send(msg_s3, message_context=ctx_s3, recipient=AgentId(type="sink", key="sink"))
    if res_appr is None:
        return False

    # 2. Multi-attempt threshold sequence (verify phantom increment on deny)
    policy_s4 = """
    RULE DELEG-101 : EVERYONE cannot delegateTask ON Task1 -> deny WHEN delegateTask COUNT >= 3 ;
    """
    engine_s4 = PolicyEngine(parse_policy(policy_s4))
    state_s4 = SessionState()
    handler_s4 = GovernanceHandler(engine_s4, session_state=state_s4)
    ctx_s4 = MessageContext(
        sender=AgentId(type="DelegatorAgent", key="del"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=MagicMock(),
        message_id="msg_s4_1",
    )
    msg_s4 = FunctionCall(id="c_s4_1", name="delegateTask", arguments=json.dumps({"task": "Task1"}))
    await handler_s4.on_send(msg_s4, message_context=ctx_s4, recipient=AgentId(type="sink", key="sink"))
    await handler_s4.on_send(msg_s4, message_context=ctx_s4, recipient=AgentId(type="sink", key="sink"))
    await handler_s4.on_send(msg_s4, message_context=ctx_s4, recipient=AgentId(type="sink", key="sink"))
    # Now count is 3. Attempt 4 must be denied.
    denied = False
    try:
        await handler_s4.on_send(msg_s4, message_context=ctx_s4, recipient=AgentId(type="sink", key="sink"))
    except ToolException as exc:
        if "[BLOCKED]" in exc.content:
            denied = True
    if not denied:
        return False
    # Check count: should still be 3 (not 4)
    if state_s4.get_action_counts().get("delegateTask", 0) != 3:
        return False

    return True


async def _run_interleaving() -> bool:
    policy = """
    RULE DELEG-101 : EVERYONE cannot delegateTask ON Task1 -> deny WHEN delegateTask COUNT >= 5 ;
    """
    engine = PolicyEngine(parse_policy(policy))
    state = SessionState()
    handler = GovernanceHandler(engine, session_state=state)

    async def call(i: int):
        ctx = MessageContext(
            sender=AgentId(type=f"Agent{i}", key=f"agent_{i}"),
            topic_id=None,
            is_rpc=True,
            cancellation_token=MagicMock(),
            message_id=f"msg_{i}",
        )
        msg = FunctionCall(id=f"call_{i}", name="delegateTask", arguments=json.dumps({"task": "Task1"}))
        try:
            res = await handler.on_send(msg, message_context=ctx, recipient=AgentId(type="sink", key="sink"))
            return ("allow", i)
        except ToolException:
            return ("deny", i)

    results = await asyncio.gather(*[call(i) for i in range(50)])
    allowed_count = sum(1 for r, _ in results if r == "allow")
    denied_count = sum(1 for r, _ in results if r == "deny")
    return allowed_count == 5 and denied_count == 45


def _run_engine_and_rules_oracle() -> bool:
    import datetime
    from shared.models import PolicyQuery, make_default_context

    # Compound temporal
    p_temp = """
    RULE T1: EVERYONE cannot act ON ANY -> deny WHEN TIME AFTER 09:00 WHEN TIME BEFORE 17:00 ;
    RULE T2: EVERYONE cannot act ON ANY -> deny WHEN TIME AFTER 22:00 WHEN TIME BEFORE 06:00 ;
    """
    engine_temp = PolicyEngine(parse_policy(p_temp))

    def make_q(action, hour):
        ctx = make_default_context()
        ctx["timestamp"] = datetime.datetime(2026, 10, 24, hour, 0, tzinfo=datetime.timezone.utc)
        return PolicyQuery(agent_id="AgentA", action=action, resource="ANY", context=ctx)

    if engine_temp.check(make_q("act", 8)).decision != "allow":
        return False
    if engine_temp.check(make_q("act", 12)).decision != "deny":
        return False
    if engine_temp.check(make_q("act", 18)).decision != "allow":
        return False
    if engine_temp.check(make_q("act", 23)).decision != "deny":
        return False
    if engine_temp.check(make_q("act", 2)).decision != "deny":
        return False

    # engine.governs
    if not engine_temp.governs("AgentA", "act"):
        return False
    if engine_temp.governs("AgentA", "unknown_act"):
        return False

    engine_deny = PolicyEngine(parse_policy("RULE R: EVERYONE cannot act ON ANY -> deny ;"), default_decision="deny")
    if not engine_deny.governs("UnknownAgent", "unmodeledTool"):
        return False

    # Priority and specificity tie-breaking
    p_spec = """
    RULE R1: EVERYONE can deploy ON ANY -> allow ;
    RULE R2: DeployAgent can deploy ON ProductionSystem -> escalate ;
    RULE R3: DeployAgent cannot deploy ON ProductionSystem -> deny ;
    """
    engine_spec = PolicyEngine(parse_policy(p_spec))
    q_spec = PolicyQuery(agent_id="DeployAgent", action="deploy", resource="ProductionSystem", context=make_default_context())
    dec = engine_spec.check(q_spec)
    if dec.decision != "deny" or dec.policy_ids != ["R3"]:
        return False

    # Allow rule on specific resource vs query resource 'ANY'
    p_allow = "RULE RA: DeployAgent can deploy ON ProductionSystem -> allow ;"
    engine_allow = PolicyEngine(parse_policy(p_allow))
    q_any = PolicyQuery(agent_id="DeployAgent", action="deploy", resource="ANY", context=make_default_context())
    dec_any = engine_allow.check(q_any)
    if dec_any.decision != "allow" or len(dec_any.policy_ids) > 0:
        return False

    engine_allow_deny = PolicyEngine(parse_policy(p_allow), default_decision="deny")
    if engine_allow_deny.check(q_any).decision != "deny":
        return False

    # Allow rule on ANY resource vs query resource 'ANY' under default deny
    p_allow_any = "RULE RA_ANY: DeployAgent can deploy ON ANY -> allow ;"
    engine_allow_any = PolicyEngine(parse_policy(p_allow_any), default_decision="deny")
    dec_aa = engine_allow_any.check(q_any)
    if dec_aa.decision != "allow" or dec_aa.policy_ids != ["RA_ANY"]:
        return False

    # Priority tie-breaking allow vs escalate
    p_esc = "RULE R_AL: DeployAgent can deploy ON ProductionSystem -> allow ; RULE R_ES: DeployAgent can deploy ON ProductionSystem -> escalate ;"
    engine_esc = PolicyEngine(parse_policy(p_esc))
    dec_esc = engine_esc.check(PolicyQuery(agent_id="DeployAgent", action="deploy", resource="ProductionSystem", context=make_default_context()))
    if dec_esc.decision != "escalate" or dec_esc.policy_ids != ["R_ES"]:
        return False

    # Specificity tie-breaking weights (ws and wr)
    p_spec_w = "RULE R_W1: EVERYONE can deploy ON ProductionSystem -> allow ; RULE R_W2: DeployAgent can deploy ON ProductionSystem -> allow ;"
    engine_sw = PolicyEngine(parse_policy(p_spec_w))
    dec_sw = engine_sw.check(PolicyQuery(agent_id="DeployAgent", action="deploy", resource="ProductionSystem", context=make_default_context()))
    if dec_sw.policy_ids != ["R_W2"]:
        return False

    p_wr = "RULE R_ANY_DENY: EVERYONE cannot deploy ON ANY -> deny ; RULE R_PROD_DENY: EVERYONE cannot deploy ON ProductionSystem -> deny ;"
    engine_wr = PolicyEngine(parse_policy(p_wr))
    dec_wr = engine_wr.check(PolicyQuery(agent_id="DeployAgent", action="deploy", resource="ProductionSystem", context=make_default_context()))
    if dec_wr.policy_ids != ["R_PROD_DENY"]:
        return False

    p_eq = "RULE R_EV_PROD: EVERYONE can deploy ON ProductionSystem -> allow ; RULE R_AG_ANY: DeployAgent can deploy ON ANY -> allow ;"
    engine_eq = PolicyEngine(parse_policy(p_eq))
    dec_eq = engine_eq.check(PolicyQuery(agent_id="DeployAgent", action="deploy", resource="ProductionSystem", context=make_default_context()))
    if dec_eq.policy_ids != ["R_EV_PROD"]:
        return False


    # Threshold count >= 1 at count=0
    p_count1 = "RULE RC1: EVERYONE cannot delegateTask ON Task1 -> deny WHEN delegateTask COUNT >= 1 ;"
    engine_count1 = PolicyEngine(parse_policy(p_count1))
    ctx_c0 = make_default_context()
    ctx_c0["action_counts"] = {}
    q_c0 = PolicyQuery(agent_id="AgentA", action="delegateTask", resource="Task1", context=ctx_c0)
    if engine_count1.check(q_c0).decision != "allow":
        return False

    return True


async def _run_handler_and_state_oracle() -> bool:
    # 1. State
    ss = SessionState()
    if ss.get_delegation_depth() != 0:
        return False
    if ss.get_action_count("deploy") != 0:
        return False
    if ss.increment_action("deploy") != 1:
        return False
    if ss.is_approved("Supervisor") is not False:
        return False
    ss.set_approval("Supervisor", True)
    if ss.is_approved("Supervisor") is not True:
        return False
    if ss.increment_delegation() != 1:
        return False
    try:
        ss.increment_action("")
        return False
    except ValidationError:
        pass
    try:
        ss.set_approval("", True)
        return False
    except ValidationError:
        pass
    ss.reset()
    if ss.get_action_count("deploy") != 0 or ss.is_approved("Supervisor") is not False or ss.get_delegation_depth() != 0:
        return False


    # 2. Handler
    policy = "RULE R1: DeployAgent cannot deploy ON ProductionSystem -> deny ;"
    engine = PolicyEngine(parse_policy(policy))
    events = []
    handler = GovernanceHandler(engine, session_state=SessionState(), event_listener=lambda e: events.append(e))

    def make_ctx(sender_type="DeployAgent"):
        return MessageContext(
            sender=AgentId(type=sender_type, key="k"),
            topic_id=None,
            is_rpc=True,
            cancellation_token=MagicMock(),
            message_id="msg1",
        )

    # Malformed JSON on governed tool -> blocked
    msg_bad = FunctionCall(id="c_bad", name="deploy", arguments="{bad json")
    try:
        await handler.on_send(msg_bad, message_context=make_ctx(), recipient=AgentId(type="s", key="s"))
        return False
    except ToolException as exc:
        if "[BLOCKED]" not in exc.content:
            return False
    if handler.last_query is None or handler.last_query.agent_id != "DeployAgent" or handler.last_query.action != "deploy":
        return False

    # Conflicting aliases on governed tool -> blocked
    msg_conf = FunctionCall(id="c_conf", name="deploy", arguments=json.dumps({"resource": "ProductionSystem", "target": "Staging"}))
    try:
        await handler.on_send(msg_conf, message_context=make_ctx(), recipient=AgentId(type="s", key="s"))
        return False
    except ToolException as exc:
        if "[BLOCKED]" not in exc.content:
            return False

    # Non-object arguments -> blocked
    msg_num = FunctionCall(id="c_num", name="deploy", arguments="123")
    try:
        await handler.on_send(msg_num, message_context=make_ctx(), recipient=AgentId(type="s", key="s"))
        return False
    except ToolException as exc:
        if "[BLOCKED]" not in exc.content:
            return False

    # Duplicate keys on governed tool -> blocked
    msg_dup = FunctionCall(id="c_dup", name="deploy", arguments='{"resource": "Prod", "resource": "Staging"}')
    try:
        await handler.on_send(msg_dup, message_context=make_ctx(), recipient=AgentId(type="s", key="s"))
        return False
    except ToolException as exc:
        if "[BLOCKED]" not in exc.content:
            return False

    # Bound keys isolation & duplicate enforcement
    h_bound = GovernanceHandler(engine, session_state=SessionState(), resource_keys={"deploy": ("server",)})
    msg_bound_ok = FunctionCall(id="c_b_ok", name="deploy", arguments=json.dumps({"server": "Staging", "environment": 12.3}))
    res_b_ok = await h_bound.on_send(msg_bound_ok, message_context=make_ctx(), recipient=AgentId(type="s", key="s"))
    if res_b_ok is None:
        return False

    msg_bound_dup = FunctionCall(id="c_b_dup", name="deploy", arguments='{"server": "s1", "server": "s2"}')
    try:
        await h_bound.on_send(msg_bound_dup, message_context=make_ctx(), recipient=AgentId(type="s", key="s"))
        return False
    except ToolException:
        pass

    # Resolver fallbacks
    h_res = GovernanceHandler(engine, session_state=SessionState(), resource_default_resolver=lambda a: "ProductionSystem")
    try:
        await h_res.on_send(FunctionCall(id="c_r_empty", name="deploy", arguments=""), message_context=make_ctx(), recipient=AgentId(type="s", key="s"))
        return False
    except ToolException:
        pass

    # Ungoverned tool -> allowed even with malformed arguments
    msg_ungov = FunctionCall(id="c_ungov", name="queryStatus", arguments="{bad json")
    res_ungov = await handler.on_send(msg_ungov, message_context=make_ctx(), recipient=AgentId(type="s", key="s"))
    if res_ungov is None:
        return False

    # Ungoverned tool with int argument -> coerced or allowed
    msg_ungov_int = FunctionCall(id="c_ungov_int", name="queryStatus", arguments=json.dumps({"resource": 999}))
    res_ungov_int = await handler.on_send(msg_ungov_int, message_context=make_ctx(), recipient=AgentId(type="s", key="s"))
    if res_ungov_int is None:
        return False

    # Event listener verification
    if len(events) == 0 or events[0].get("type") != "governance_decision" or "latency_ms" not in events[0]:
        return False

    return True


async def run_fast_oracle_suite() -> Dict[str, Any]:
    # 1. Stub scenarios
    attempts, cm, fidelity_errors = await _run_stub_scenarios()
    stub_ok = (
        len(fidelity_errors) == 0
        and len(attempts) == 21
        and cm["tp"] == 9
        and cm["tn"] == 12
        and cm["fp"] == 0
        and cm["fn"] == 0
        and cm["decision_type_agreement_rate"] == 100.0
    )

    # 2. Grid differential
    grid_disagreements = _run_grid_differential()
    grid_ok = (grid_disagreements == 0)

    # 3. Sequences
    seq_ok = await _run_sequences()

    # 4. Interleaving
    interleaving_ok = await _run_interleaving()

    # 5. Engine & rules coverage
    engine_rules_ok = _run_engine_and_rules_oracle()

    # 6. Handler & state coverage
    handler_state_ok = await _run_handler_and_state_oracle()

    passed = stub_ok and grid_ok and seq_ok and interleaving_ok and engine_rules_ok and handler_state_ok
    return {
        "passed": passed,
        "stub_ok": stub_ok,
        "cm": cm,
        "fidelity_errors": fidelity_errors,
        "grid_disagreements": grid_disagreements,
        "seq_ok": seq_ok,
        "interleaving_ok": interleaving_ok,
        "engine_rules_ok": engine_rules_ok,
        "handler_state_ok": handler_state_ok,
    }


def main():
    res = asyncio.run(run_fast_oracle_suite())
    if res["passed"]:
        print("PASS")
        return 0
    else:
        print(f"FAIL: {res}")
        return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
