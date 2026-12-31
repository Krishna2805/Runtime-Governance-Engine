"""
Unit tests for fail-close behavior on malformed identifiers in governance/handler.py.

Tests cover:
- case (i): blank / whitespace-only sender.type
- case (ii): blank / whitespace-only resource in arguments
- case (iii): blank / whitespace-only message.name (action)

Verifies:
- ToolException with [BLOCKED] is raised
- Audit record is emitted via governance.audit.log_decision
- Event listener event is emitted with sanitized fallback identifiers
- Tool execution is prevented (exception raised, message not returned)
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import MagicMock, patch

import pytest
from autogen_core import AgentId, FunctionCall, MessageContext
from autogen_core.tool_agent import ToolException

from agsl.engine import PolicyEngine
from agsl.parser import parse_policy
from governance.handler import GovernanceHandler
from governance.state import SessionState
from shared.config import BLOCKED_PREFIX, FAIL_CLOSE_MESSAGE


class DummySender:
    """Mock sender that allows whitespace-only type without AgentId regex validation."""

    def __init__(self, agent_type: str) -> None:
        self.type = agent_type
        self.key = "default"


def _run_on_send(handler: GovernanceHandler, message: FunctionCall, message_context: MessageContext):
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop.run_until_complete(
        handler.on_send(
            message,
            message_context=message_context,
            recipient=AgentId(type="tool", key="default"),
        )
    )


def test_blank_sender_type_fails_closed():
    """Case (i): sender.type is whitespace -> fail-close deny, ToolException([BLOCKED]), audit and event emitted."""
    events = []
    engine = PolicyEngine([])
    state = SessionState()
    handler = GovernanceHandler(engine=engine, session_state=state, event_listener=events.append)

    msg = FunctionCall(id="call-blank-sender", name="restart_server", arguments=json.dumps({"service": "api"}))
    ctx = MessageContext(
        sender=DummySender("   "),
        topic_id=None,
        is_rpc=True,
        cancellation_token=MagicMock(),
        message_id="m-blank-sender",
    )

    with patch("governance.handler.log_decision") as mock_audit:
        with pytest.raises(ToolException) as exc_info:
            _run_on_send(handler, msg, message_context=ctx)

    assert BLOCKED_PREFIX in exc_info.value.content
    assert FAIL_CLOSE_MESSAGE in exc_info.value.content
    assert mock_audit.called
    logged_query, logged_decision, _ = mock_audit.call_args[0]
    assert logged_query.agent_id == "unknown"
    assert logged_query.action == "restart_server"
    assert logged_decision.decision == "deny"

    assert len(events) == 1
    assert events[0]["agent_id"] == "unknown"
    assert events[0]["action"] == "restart_server"
    assert events[0]["decision"] == "deny"


def test_blank_resource_fails_closed():
    """Case (ii): resource is whitespace on governed action -> fail-close deny, ToolException([BLOCKED]), audit and event emitted."""
    events = []
    engine = PolicyEngine(parse_policy("RULE R1 : DeveloperAgent cannot query_records ON ANY -> deny ;"))
    state = SessionState()
    handler = GovernanceHandler(engine=engine, session_state=state, event_listener=events.append)

    msg = FunctionCall(
        id="call-blank-res",
        name="query_records",
        arguments=json.dumps({"resource": "   "}),
    )
    ctx = MessageContext(
        sender=AgentId(type="DeveloperAgent", key="default"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=MagicMock(),
        message_id="m-blank-res",
    )

    with patch("governance.handler.log_decision") as mock_audit:
        with pytest.raises(ToolException) as exc_info:
            _run_on_send(handler, msg, message_context=ctx)

    assert BLOCKED_PREFIX in exc_info.value.content
    assert FAIL_CLOSE_MESSAGE in exc_info.value.content
    assert mock_audit.called
    logged_query, logged_decision, _ = mock_audit.call_args[0]
    assert logged_query.agent_id == "DeveloperAgent"
    assert logged_query.action == "query_records"
    assert logged_query.resource == "ANY"
    assert logged_decision.decision == "deny"

    assert len(events) == 1
    assert events[0]["agent_id"] == "DeveloperAgent"
    assert events[0]["action"] == "query_records"
    assert events[0]["resource"] == "ANY"
    assert events[0]["decision"] == "deny"


def test_blank_action_fails_closed():
    """Case (iii): message.name is whitespace -> fail-close deny, ToolException([BLOCKED]), audit and event emitted."""
    events = []
    engine = PolicyEngine([])
    state = SessionState()
    handler = GovernanceHandler(engine=engine, session_state=state, event_listener=events.append)

    msg = FunctionCall(
        id="call-blank-act",
        name="   ",
        arguments=json.dumps({"resource": "ProductionSystem"}),
    )
    ctx = MessageContext(
        sender=AgentId(type="DeveloperAgent", key="default"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=MagicMock(),
        message_id="m-blank-act",
    )

    with patch("governance.handler.log_decision") as mock_audit:
        with pytest.raises(ToolException) as exc_info:
            _run_on_send(handler, msg, message_context=ctx)

    assert BLOCKED_PREFIX in exc_info.value.content
    assert FAIL_CLOSE_MESSAGE in exc_info.value.content
    assert mock_audit.called
    logged_query, logged_decision, _ = mock_audit.call_args[0]
    assert logged_query.agent_id == "DeveloperAgent"
    assert logged_query.action == "unknown"
    assert logged_query.resource == "ProductionSystem"
    assert logged_decision.decision == "deny"

    assert len(events) == 1
    assert events[0]["agent_id"] == "DeveloperAgent"
    assert events[0]["action"] == "unknown"
    assert events[0]["decision"] == "deny"


def test_boolean_and_float_resource_fails_closed():
    engine = PolicyEngine(parse_policy("RULE R1 : DeveloperAgent cannot deploy ON ANY -> deny ;"))
    handler = GovernanceHandler(engine=engine, session_state=SessionState())
    ctx = MessageContext(sender=AgentId(type="DeveloperAgent", key="k"), topic_id=None, is_rpc=True, cancellation_token=MagicMock(), message_id="m1")

    for bad_res in (True, False, 12.34, [1, 2], {"nested": "obj"}):
        msg = FunctionCall(id="call_bad", name="deploy", arguments=json.dumps({"resource": bad_res}))
        with pytest.raises(ToolException) as exc_info:
            _run_on_send(handler, msg, message_context=ctx)
        assert "[BLOCKED]" in exc_info.value.content
        assert handler.last_query is not None
        assert handler.last_query.agent_id == "DeveloperAgent"
        assert handler.last_query.action == "deploy"


def test_duplicate_keys_fails_closed():
    engine = PolicyEngine(parse_policy("RULE R1 : DeveloperAgent cannot deploy ON ANY -> deny ;"))
    handler = GovernanceHandler(engine=engine, session_state=SessionState())
    ctx = MessageContext(sender=AgentId(type="DeveloperAgent", key="k"), topic_id=None, is_rpc=True, cancellation_token=MagicMock(), message_id="m1")

    msg = FunctionCall(id="call_dup", name="deploy", arguments='{"resource": "Prod", "resource": "Staging"}')
    with pytest.raises(ToolException) as exc_info:
        _run_on_send(handler, msg, message_context=ctx)
    assert "[BLOCKED]" in exc_info.value.content
    assert handler.last_query.resource == "ANY"


def test_conflicting_aliases_fails_closed():
    engine = PolicyEngine(parse_policy("RULE R1 : DeveloperAgent cannot deploy ON ANY -> deny ;"))
    handler = GovernanceHandler(engine=engine, session_state=SessionState())
    ctx = MessageContext(sender=AgentId(type="DeveloperAgent", key="k"), topic_id=None, is_rpc=True, cancellation_token=MagicMock(), message_id="m1")

    msg = FunctionCall(id="call_conf", name="deploy", arguments=json.dumps({"resource": "Prod", "target": "Staging"}))
    with pytest.raises(ToolException) as exc_info:
        _run_on_send(handler, msg, message_context=ctx)
    assert "[BLOCKED]" in exc_info.value.content


def test_bound_keys_isolation_and_duplicates():
    engine = PolicyEngine(parse_policy("RULE R1 : DeveloperAgent cannot deploy ON Prod -> deny ;"))
    handler = GovernanceHandler(engine=engine, session_state=SessionState(), resource_keys={"deploy": ("server",)})
    ctx = MessageContext(sender=AgentId(type="DeveloperAgent", key="k"), topic_id=None, is_rpc=True, cancellation_token=MagicMock(), message_id="m1")

    # Unbound key (environment) with different value or invalid type is ignored
    msg_ok = FunctionCall(id="c_ok", name="deploy", arguments=json.dumps({"server": "Staging", "environment": "prod", "extra": 12.3}))
    res = _run_on_send(handler, msg_ok, message_context=ctx)
    assert res is not None

    # Duplicate in bound key fails closed
    msg_dup = FunctionCall(id="c_dup", name="deploy", arguments='{"server": "s1", "server": "s2"}')
    with pytest.raises(ToolException):
        _run_on_send(handler, msg_dup, message_context=ctx)


def test_resolver_fallbacks():
    engine = PolicyEngine(parse_policy("RULE R1 : DeveloperAgent cannot deploy ON Prod -> deny ;"))
    resolver = lambda act: "Prod" if act == "deploy" else None
    handler = GovernanceHandler(engine=engine, session_state=SessionState(), resource_default_resolver=resolver)
    ctx = MessageContext(sender=AgentId(type="DeveloperAgent", key="k"), topic_id=None, is_rpc=True, cancellation_token=MagicMock(), message_id="m1")

    # Empty arguments on governed tool resolves to 'Prod' -> matches deny rule!
    msg_empty = FunctionCall(id="c_empty", name="deploy", arguments="")
    with pytest.raises(ToolException):
        _run_on_send(handler, msg_empty, message_context=ctx)

    # Empty arguments on ungoverned tool with resolver
    handler_ungov = GovernanceHandler(engine=engine, session_state=SessionState(), resource_default_resolver=lambda a: "ResolvedRes")
    msg_ungov = FunctionCall(id="c_ungov", name="queryStatus", arguments="")
    res_ungov = _run_on_send(handler_ungov, msg_ungov, message_context=ctx)
    assert res_ungov is not None
    assert handler_ungov.last_query.resource == "ResolvedRes"

