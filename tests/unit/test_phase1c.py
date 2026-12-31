"""
Unit tests for Phase 1c: extraction scoping, integer coercion, and per-tool resource binding.
"""

from __future__ import annotations

import json
import os
import pytest
from autogen_core import AgentId, CancellationToken, FunctionCall, MessageContext
from autogen_core.tool_agent import ToolException

from agsl.engine import PolicyEngine
from agsl.parser import parse_policy
from governance.handler import GovernanceHandler
from governance.state import SessionState


def test_policy_engine_governs():
    rules_text = (
        "RULE R1 : SupportAgent cannot issueRefund ON ANY -> deny ;\n"
        "RULE R2 : EVERYONE cannot delegateTask ON ANY -> deny ;\n"
    )
    rules = parse_policy(rules_text)
    engine = PolicyEngine(rules=rules)

    # Explicit principal match
    assert engine.governs("SupportAgent", "issueRefund") is True
    assert engine.governs("BillingAgent", "issueRefund") is False

    # Wildcard EVERYONE principal match
    assert engine.governs("SupportAgent", "delegateTask") is True
    assert engine.governs("WorkerAgent", "delegateTask") is True

    # Ungoverned action
    assert engine.governs("SupportAgent", "lookupOrder") is False
    assert engine.governs("Anyone", "unmodeled_action") is False

    # default_decision == "deny" always governs
    engine_deny = PolicyEngine(rules=rules, default_decision="deny")
    assert engine_deny.governs("SupportAgent", "lookupOrder") is True
    assert engine_deny.governs("Anyone", "unmodeled_action") is True


@pytest.mark.asyncio
async def test_governance_handler_ungoverned_extraction_does_not_fail_close():
    rules = parse_policy("RULE R1 : DeployAgent cannot deploy ON ProductionSystem -> deny ;")
    engine = PolicyEngine(rules=rules)
    session_state = SessionState()
    handler = GovernanceHandler(engine=engine, session_state=session_state)

    sender_ctx = MessageContext(
        sender=AgentId(type="DeployAgent", key="default"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=CancellationToken(),
        message_id="msg_test",
    )
    recipient = AgentId(type="ToolExecutor", key="default")

    async def call_action(action: str, args: str) -> str:
        call = FunctionCall(id="c1", name=action, arguments=args)
        try:
            await handler.on_send(call, message_context=sender_ctx, recipient=recipient)
            return handler.last_decision.decision if handler.last_decision else "allow"
        except (Exception, ToolException):
            return handler.last_decision.decision if handler.last_decision else "deny"

    # 1. Ungoverned action ('audit_log') with extraction problems does NOT fail-close
    assert await call_action("audit_log", "{malformed: json") == "allow"
    assert await call_action("audit_log", "[1, 2]") == "allow"
    assert await call_action("audit_log", '{"server": "a", "server": "b"}') == "allow"
    assert await call_action("audit_log", '{"server": "s1", "environment": "env1"}') == "allow"
    assert await call_action("audit_log", '{"account_id": 12345}') == "allow"

    # 2. Governed action ('deploy') keeps all Phase 1 fail-close protections
    assert await call_action("deploy", "{malformed: json") == "deny"
    assert await call_action("deploy", "[1, 2]") == "deny"
    assert await call_action("deploy", '{"server": "a", "server": "b"}') == "deny"
    assert await call_action("deploy", '{"server": "s1", "environment": "env1"}') == "deny"


@pytest.mark.asyncio
async def test_non_bool_int_coercion_on_governed_action():
    rules = parse_policy("RULE R1 : DeployAgent cannot deploy ON Prod9999 -> deny ;")
    engine = PolicyEngine(rules=rules)
    session_state = SessionState()
    handler = GovernanceHandler(engine=engine, session_state=session_state)

    sender_ctx = MessageContext(
        sender=AgentId(type="DeployAgent", key="default"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=CancellationToken(),
        message_id="msg_test_int",
    )
    recipient = AgentId(type="ToolExecutor", key="default")

    async def call_deploy(args: str) -> str:
        call = FunctionCall(id="c1", name="deploy", arguments=args)
        try:
            await handler.on_send(call, message_context=sender_ctx, recipient=recipient)
            return handler.last_decision.decision if handler.last_decision else "allow"
        except (Exception, ToolException):
            return handler.last_decision.decision if handler.last_decision else "deny"

    # Integer coerced to string: 9999 coerced to "9999", does not match Prod9999 -> allow
    assert await call_deploy('{"resource": 9999}') == "allow"
    # Integer coerced to string: 9999 on rule matching Prod9999 does not match, but on rule matching 9999 via Rule obj matches
    # Alias integer coerced to string: server=9999 coerced to "9999" -> allow (does not fail-close with ValueError)
    assert await call_deploy('{"server": 9999}') == "allow"

    # Bool, float, list, dict, null must still fail-close
    assert await call_deploy('{"resource": true}') == "deny"
    assert await call_deploy('{"resource": false}') == "deny"
    assert await call_deploy('{"resource": 99.9}') == "deny"
    assert await call_deploy('{"resource": [9999]}') == "deny"
    assert await call_deploy('{"resource": {"id": 9999}}') == "deny"
    assert await call_deploy('{"resource": null}') == "deny"


@pytest.mark.asyncio
async def test_opt_in_per_tool_binding():
    rules = parse_policy("RULE R1 : FinanceAgent cannot transferFunds ON AccountB -> deny ;")
    engine = PolicyEngine(rules=rules)
    session_state = SessionState()

    # Bind transferFunds to ('resource', 'target') only. Unbound 'server' is ignored.
    binding = {
        "transferFunds": ("resource", "target"),
    }
    handler = GovernanceHandler(engine=engine, session_state=session_state, resource_keys=binding)

    sender_ctx = MessageContext(
        sender=AgentId(type="FinanceAgent", key="default"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=CancellationToken(),
        message_id="msg_test_binding",
    )
    recipient = AgentId(type="ToolExecutor", key="default")

    async def call_transfer(args: str) -> str:
        call = FunctionCall(id="c1", name="transferFunds", arguments=args)
        try:
            await handler.on_send(call, message_context=sender_ctx, recipient=recipient)
            return handler.last_decision.decision if handler.last_decision else "allow"
        except (Exception, ToolException):
            return handler.last_decision.decision if handler.last_decision else "deny"

    # Bound key 'target' is consulted: AccountB matches deny
    assert await call_transfer('{"target": "AccountB"}') == "deny"
    # Bound key 'target' is AccountA -> allow
    assert await call_transfer('{"target": "AccountA"}') == "allow"
    # Unbound alias-named key 'server' is ignored: does not create ambiguity!
    assert await call_transfer('{"target": "AccountA", "server": "AccountB"}') == "allow"
    # Unbound key having non-string value is ignored!
    assert await call_transfer('{"target": "AccountA", "server": [1, 2, 3]}') == "allow"
    # Bound key non-string still fails close!
    assert await call_transfer('{"target": [1, 2, 3]}') == "deny"
