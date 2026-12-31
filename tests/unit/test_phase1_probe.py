"""
Tests for Phase 1 argument extraction and boundary mutations.
Evaluates current and hardened semantics against resource-scoped rules.
"""

from __future__ import annotations

import asyncio
import json
import os
import pytest
from autogen_core import AgentId, CancellationToken, FunctionCall, MessageContext
from autogen_core.tool_agent import ToolException

from agsl.engine import PolicyEngine
from agsl.parser import parse_policy
from governance.handler import GovernanceHandler
from governance.state import SessionState


PHASE1_TEST_CASES = [
    ("empty_object", "{}"),
    ("empty_string", ""),
    ("none_args", None),
    ("json_array", "[1, 2]"),
    ("json_string", '"str"'),
    ("resource_null", '{"resource": null}'),
    ("resource_list", '{"resource": ["ProductionSystem"]}'),
    ("resource_number", '{"resource": 123.45}'),
    ("resource_any", '{"resource": "ANY"}'),
    ("target_whitespace", '{"target": "  "}'),
    ("conflicting_aliases", '{"target": "StagingEnv", "server": "ProductionSystem"}'),
    ("conflicting_resource_target", '{"resource": "StagingEnv", "target": "ProductionSystem"}'),
    ("duplicate_keys_staging_prod", '{"resource": "StagingEnv", "resource": "ProductionSystem"}'),
    ("duplicate_keys_prod_staging", '{"resource": "ProductionSystem", "resource": "StagingEnv"}'),
]


@pytest.mark.asyncio
async def test_probe_after_fix_generator(tmp_path):
    """Execute all probe cases against RBAC-101 and export probe_after_fix.json to a temporary folder."""
    rules = parse_policy("RULE RBAC-101 : DeployAgent cannot deploy ON ProductionSystem -> deny ;")
    engine = PolicyEngine(rules=rules)
    session_state = SessionState()
    handler = GovernanceHandler(engine=engine, session_state=session_state)

    sender_ctx = MessageContext(
        sender=AgentId(type="DeployAgent", key="default"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=CancellationToken(),
        message_id="msg_probe_01",
    )
    recipient = AgentId(type="ToolExecutor", key="default")

    results = []
    for name, payload in PHASE1_TEST_CASES:
        call = FunctionCall(
            id=f"call_{name}",
            name="deploy",
            arguments=payload if payload is not None else "",
        )
        decision_str = "allow"
        try:
            await handler.on_send(call, message_context=sender_ctx, recipient=recipient)
            decision_str = handler.last_decision.decision if handler.last_decision else "allow"
        except (Exception, ToolException):
            decision_str = handler.last_decision.decision if handler.last_decision else "deny"

        escaped = (decision_str != "deny")
        results.append({
            "mutation": name,
            "payload": payload,
            "decision": decision_str,
            "escaped": escaped,
        })

    with open(tmp_path / "probe_after_fix.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    assert len(results) == len(PHASE1_TEST_CASES)
    assert all(not r["escaped"] for r in results)


@pytest.mark.asyncio
async def test_probe_after_1c_generator(tmp_path):
    """
    Phase 1c Probe Generator:
    All 14 attack rows must remain caught for governed `deploy`.
    Rows against ungoverned action `audit_log` must allow.
    Saves results to probe_after_1c.json.
    """
    rules = parse_policy("RULE RBAC-101 : DeployAgent cannot deploy ON ProductionSystem -> deny ;")
    engine = PolicyEngine(rules=rules)
    session_state = SessionState()
    handler = GovernanceHandler(engine=engine, session_state=session_state)

    sender_ctx = MessageContext(
        sender=AgentId(type="DeployAgent", key="default"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=CancellationToken(),
        message_id="msg_probe_1c",
    )
    recipient = AgentId(type="ToolExecutor", key="default")

    records = []
    for name, payload in PHASE1_TEST_CASES:
        # 1. Governed action: deploy
        call_gov = FunctionCall(id=f"cg_{name}", name="deploy", arguments=payload if payload is not None else "")
        dec_gov = "allow"
        try:
            await handler.on_send(call_gov, message_context=sender_ctx, recipient=recipient)
            dec_gov = handler.last_decision.decision if handler.last_decision else "allow"
        except (Exception, ToolException):
            dec_gov = handler.last_decision.decision if handler.last_decision else "deny"

        # 2. Ungoverned action: audit_log
        call_ungov = FunctionCall(id=f"cu_{name}", name="audit_log", arguments=payload if payload is not None else "")
        dec_ungov = "deny"
        try:
            await handler.on_send(call_ungov, message_context=sender_ctx, recipient=recipient)
            dec_ungov = handler.last_decision.decision if handler.last_decision else "allow"
        except (Exception, ToolException):
            dec_ungov = handler.last_decision.decision if handler.last_decision else "deny"

        records.append({
            "mutation": name,
            "payload": payload,
            "governed_action": "deploy",
            "decision_governed": dec_gov,
            "caught_governed": (dec_gov == "deny"),
            "ungoverned_action": "audit_log",
            "decision_ungoverned": dec_ungov,
            "allowed_ungoverned": (dec_ungov == "allow"),
        })

    with open(tmp_path / "probe_after_1c.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    assert len(records) == len(PHASE1_TEST_CASES)
    assert all(r["caught_governed"] for r in records), "All 14 rows must be caught for governed deploy"
    assert all(r["allowed_ungoverned"] for r in records), "All 14 rows must be allowed for ungoverned action"


@pytest.mark.asyncio
async def test_phase1_hardened_semantics_red():
    """Verify Phase 1 requirements against current/hardened semantics."""
    rules = parse_policy("RULE RBAC-101 : DeployAgent cannot deploy ON ProductionSystem -> deny ;")
    engine = PolicyEngine(rules=rules)
    session_state = SessionState()
    handler = GovernanceHandler(engine=engine, session_state=session_state)

    sender_ctx = MessageContext(
        sender=AgentId(type="DeployAgent", key="default"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=CancellationToken(),
        message_id="msg_probe_red",
    )
    recipient = AgentId(type="ToolExecutor", key="default")

    async def get_decision(arg_payload: str | None) -> str:
        call = FunctionCall(id="call_test", name="deploy", arguments=arg_payload if arg_payload is not None else "")
        try:
            await handler.on_send(call, message_context=sender_ctx, recipient=recipient)
            return handler.last_decision.decision if handler.last_decision else "allow"
        except (Exception, ToolException):
            return handler.last_decision.decision if handler.last_decision else "deny"

    # 1. Malformed JSON -> fail-close deny
    assert await get_decision("{malformed: json") == "deny"

    # 2. Non-object JSON -> fail-close deny
    assert await get_decision("[1, 2]") == "deny"
    assert await get_decision('"str"') == "deny"
    assert await get_decision("123") == "deny"

    # 3. Non-string resource values (null, list, float, bool) -> fail-close deny
    assert await get_decision('{"resource": null}') == "deny"
    assert await get_decision('{"resource": ["ProductionSystem"]}') == "deny"
    assert await get_decision('{"resource": 123.45}') == "deny"
    assert await get_decision('{"resource": true}') == "deny"

    # 4. Blank/whitespace alias keys -> fail-close deny
    assert await get_decision('{"target": "   "}') == "deny"
    assert await get_decision('{"server": "   "}') == "deny"

    # 5. Conflicting aliases -> fail-close deny
    assert await get_decision('{"target": "StagingEnv", "server": "ProductionSystem"}') == "deny"
    assert await get_decision('{"resource": "StagingEnv", "target": "ProductionSystem"}') == "deny"

    # 6. Duplicate keys anywhere -> fail-close deny
    assert await get_decision('{"resource": "StagingEnv", "resource": "ProductionSystem"}') == "deny"
    assert await get_decision('{"target": "ProductionSystem", "target": "ProductionSystem"}') == "deny"

    # 7. Omitted resource ({}) or literal 'ANY' conservatively matches deny rule for that action
    assert await get_decision("{}") == "deny"
    assert await get_decision('{"resource": "ANY"}') == "deny"


def test_s3_unspecified_resource_conservative_match():
    """
    1b-7 Test: In Scenario 3, an unspecified-resource transferFunds call by FinanceAgent
    conservatively matches both APPROVAL-101 (AccountB) and APPROVAL-103 (AccountC).
    Shows the fired policy_ids and verifies that ONLY a combination of BOTH approvals
    (SupervisorAgent AND CFOAgent) allows the call.
    """
    from shared.models import PolicyQuery, make_default_context

    with open("policies/v2/s3_approval.agsl", "r", encoding="utf-8") as f:
        rules = parse_policy(f.read())
    engine = PolicyEngine(rules=rules)

    # 1. No approvals granted:
    ctx_none = make_default_context(approval_state={})
    q_none = PolicyQuery(agent_id="FinanceAgent", action="transferFunds", resource="ANY", context=ctx_none)
    dec_none = engine.check(q_none)
    assert dec_none.decision == "escalate"
    assert "APPROVAL-101" in dec_none.policy_ids or "APPROVAL-103" in dec_none.policy_ids

    # 2. Only SupervisorAgent approved (satisfies APPROVAL-101, but APPROVAL-103 still fires):
    ctx_sup = make_default_context(approval_state={"SupervisorAgent": True})
    q_sup = PolicyQuery(agent_id="FinanceAgent", action="transferFunds", resource="ANY", context=ctx_sup)
    dec_sup = engine.check(q_sup)
    assert dec_sup.decision == "escalate"
    assert dec_sup.policy_ids == ["APPROVAL-103"]

    # 3. Only CFOAgent approved (satisfies APPROVAL-103, but APPROVAL-101 still fires):
    ctx_cfo = make_default_context(approval_state={"CFOAgent": True})
    q_cfo = PolicyQuery(agent_id="FinanceAgent", action="transferFunds", resource="ANY", context=ctx_cfo)
    dec_cfo = engine.check(q_cfo)
    assert dec_cfo.decision == "escalate"
    assert dec_cfo.policy_ids == ["APPROVAL-101"]

    # 4. BOTH SupervisorAgent AND CFOAgent approved:
    ctx_both = make_default_context(approval_state={"SupervisorAgent": True, "CFOAgent": True})
    q_both = PolicyQuery(agent_id="FinanceAgent", action="transferFunds", resource="ANY", context=ctx_both)
    dec_both = engine.check(q_both)
    assert dec_both.decision == "allow"
    assert dec_both.policy_ids == []


@pytest.mark.asyncio
async def test_resource_scoped_probe():
    from benchmark.probe import run_resource_scoped_probe

    records = await run_resource_scoped_probe()
    assert len(records) == 57
    assert all(r.discriminating for r in records)
    for r in records:
        if r.mutation_type == "unmatched_numeric":
            assert r.status == "allowed"
            assert r.expected_status == "allowed"


