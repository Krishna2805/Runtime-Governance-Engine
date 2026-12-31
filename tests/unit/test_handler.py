"""
Unit tests for governance/handler.py — the GovernanceHandler interceptor.

Tests cover:
- Pass-through of non-FunctionCall messages
- Allow decisions (action count increment, delegation depth increment)
- Deny decisions (ToolException with BLOCKED prefix, no state mutation)
- Escalate decisions (ToolException with ESCALATED prefix)
- Fail-close behavior (engine errors, context build errors)
- Field extraction (agent_id from sender.type, resource from arguments)

OWNERSHIP: Member 2 (Runtime Track).
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from autogen_core import AgentId, FunctionCall, MessageContext
from autogen_core.tool_agent import ToolException

from governance.handler import GovernanceHandler
from governance.state import SessionState
from shared.config import BLOCKED_PREFIX, ESCALATED_PREFIX, FAIL_CLOSE_MESSAGE
from shared.models import PolicyDecision, PolicyQuery


# ---------------------------------------------------------------------------
# Mock policy engines
# ---------------------------------------------------------------------------


class AlwaysAllowEngine:
    """Stub engine that always returns 'allow'."""

    def check(self, query: PolicyQuery) -> PolicyDecision:
        return PolicyDecision(decision='allow', policy_ids=['rule-1'], message='Allowed')

    def reload(self, rules: list) -> None:
        pass


class AlwaysDenyEngine:
    """Stub engine that always returns 'deny'."""

    def check(self, query: PolicyQuery) -> PolicyDecision:
        return PolicyDecision(
            decision='deny', policy_ids=['rule-2'],
            message='Access denied by policy',
        )

    def reload(self, rules: list) -> None:
        pass


class AlwaysEscalateEngine:
    """Stub engine that always returns 'escalate'."""

    def check(self, query: PolicyQuery) -> PolicyDecision:
        return PolicyDecision(
            decision='escalate', policy_ids=['rule-3'],
            message='Requires supervisor approval',
        )

    def reload(self, rules: list) -> None:
        pass


class ExplodingEngine:
    """Stub engine that always raises RuntimeError."""

    def check(self, query: PolicyQuery) -> PolicyDecision:
        raise RuntimeError("Engine internal error")

    def reload(self, rules: list) -> None:
        pass


class RecordingEngine:
    """Stub engine that records the query and returns allow."""

    def __init__(self) -> None:
        self.last_query: PolicyQuery | None = None

    def check(self, query: PolicyQuery) -> PolicyDecision:
        self.last_query = query
        return PolicyDecision(decision='allow', policy_ids=[], message='OK')

    def reload(self, rules: list) -> None:
        pass


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


FIXED_TIME = datetime(2026, 8, 16, 12, 0, 0, tzinfo=timezone.utc)


def _make_message_context(
    sender_type: str = 'DeveloperAgent',
    sender_key: str = 'default',
    message_id: str = 'msg-001',
) -> MessageContext:
    """Create a MessageContext with controlled values."""
    sender = AgentId(type=sender_type, key=sender_key)
    return MessageContext(
        sender=sender,
        topic_id=None,
        is_rpc=True,
        cancellation_token=MagicMock(),
        message_id=message_id,
    )


def _make_function_call(
    call_id: str = 'call-001',
    name: str = 'deploy',
    arguments: dict | None = None,
) -> FunctionCall:
    """Create a FunctionCall with controlled values."""
    if arguments is None:
        arguments = {'resource': 'ProductionSystem'}
    return FunctionCall(id=call_id, name=name, arguments=json.dumps(arguments))


def _make_recipient() -> AgentId:
    """Create a recipient AgentId."""
    return AgentId(type='TargetAgent', key='default')


def _run_on_send(handler, message, message_context=None, recipient=None):
    """Run on_send synchronously for testing."""
    if message_context is None:
        message_context = _make_message_context()
    if recipient is None:
        recipient = _make_recipient()
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop.run_until_complete(
        handler.on_send(
            message, message_context=message_context, recipient=recipient,
        )
    )


# ---------------------------------------------------------------------------
# TestGovernanceHandlerPassThrough
# ---------------------------------------------------------------------------


class TestGovernanceHandlerPassThrough:
    """Tests for non-FunctionCall message pass-through."""

    def test_string_message_passes_through(self) -> None:
        """String messages are not intercepted."""
        handler = GovernanceHandler(AlwaysDenyEngine(), session_state=SessionState())
        result = _run_on_send(handler, "hello world")
        assert result == "hello world"

    def test_dict_message_passes_through(self) -> None:
        """Dict messages are not intercepted."""
        handler = GovernanceHandler(AlwaysDenyEngine(), session_state=SessionState())
        msg = {'type': 'chat', 'content': 'hi'}
        result = _run_on_send(handler, msg)
        assert result == msg

    def test_none_message_passes_through(self) -> None:
        """None messages pass through."""
        handler = GovernanceHandler(AlwaysDenyEngine(), session_state=SessionState())
        result = _run_on_send(handler, None)
        assert result is None

    def test_integer_message_passes_through(self) -> None:
        """Integer messages are not intercepted."""
        handler = GovernanceHandler(AlwaysDenyEngine(), session_state=SessionState())
        result = _run_on_send(handler, 42)
        assert result == 42


# ---------------------------------------------------------------------------
# TestGovernanceHandlerAllow
# ---------------------------------------------------------------------------


class TestGovernanceHandlerAllow:
    """Tests for 'allow' decision handling."""

    def test_allow_returns_message_unchanged(self) -> None:
        """Allow decision returns the original FunctionCall."""
        ss = SessionState()
        handler = GovernanceHandler(
            AlwaysAllowEngine(), session_state=ss,
            time_provider=lambda: FIXED_TIME,
        )
        msg = _make_function_call()
        result = _run_on_send(handler, msg)
        assert result is msg

    def test_allow_increments_action_count(self) -> None:
        """Allow decision increments the action count for the action name."""
        ss = SessionState()
        handler = GovernanceHandler(
            AlwaysAllowEngine(), session_state=ss,
            time_provider=lambda: FIXED_TIME,
        )
        _run_on_send(handler, _make_function_call(name='deploy'))
        assert ss.get_action_count('deploy') == 1

    def test_allow_increments_action_count_multiple(self) -> None:
        """Multiple allows increment the action count cumulatively."""
        ss = SessionState()
        handler = GovernanceHandler(
            AlwaysAllowEngine(), session_state=ss,
            time_provider=lambda: FIXED_TIME,
        )
        _run_on_send(handler, _make_function_call(name='deploy'))
        _run_on_send(handler, _make_function_call(name='deploy'))
        _run_on_send(handler, _make_function_call(name='deploy'))
        assert ss.get_action_count('deploy') == 3

    def test_allow_delegation_increments_delegation_depth(self) -> None:
        """Delegation action on allow also increments delegation depth."""
        ss = SessionState()
        handler = GovernanceHandler(
            AlwaysAllowEngine(), session_state=ss,
            time_provider=lambda: FIXED_TIME,
        )
        msg = _make_function_call(
            name='delegateTask',
            arguments={'resource': 'Task1', 'delegate_to': 'ExternalAgent'},
        )
        _run_on_send(handler, msg)
        assert ss.get_delegation_depth() == 1
        assert ss.get_action_count('delegateTask') == 1

    def test_allow_non_delegation_does_not_increment_depth(self) -> None:
        """Non-delegation actions do not increment delegation depth."""
        ss = SessionState()
        handler = GovernanceHandler(
            AlwaysAllowEngine(), session_state=ss,
            time_provider=lambda: FIXED_TIME,
        )
        _run_on_send(handler, _make_function_call(name='deploy'))
        assert ss.get_delegation_depth() == 0


# ---------------------------------------------------------------------------
# TestGovernanceHandlerDeny
# ---------------------------------------------------------------------------


class TestGovernanceHandlerDeny:
    """Tests for 'deny' decision handling."""

    def test_deny_raises_tool_exception(self) -> None:
        """Deny decision raises ToolException."""
        ss = SessionState()
        handler = GovernanceHandler(
            AlwaysDenyEngine(), session_state=ss,
            time_provider=lambda: FIXED_TIME,
        )
        with pytest.raises(ToolException) as exc_info:
            _run_on_send(handler, _make_function_call())
        assert BLOCKED_PREFIX in exc_info.value.content

    def test_deny_tool_exception_contains_message(self) -> None:
        """ToolException content includes the policy's deny message."""
        handler = GovernanceHandler(
            AlwaysDenyEngine(), session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
        )
        with pytest.raises(ToolException) as exc_info:
            _run_on_send(handler, _make_function_call())
        assert 'Access denied by policy' in exc_info.value.content

    def test_deny_does_not_increment_action_count(self) -> None:
        """Deny does NOT update session state."""
        ss = SessionState()
        handler = GovernanceHandler(
            AlwaysDenyEngine(), session_state=ss,
            time_provider=lambda: FIXED_TIME,
        )
        with pytest.raises(ToolException):
            _run_on_send(handler, _make_function_call(name='deploy'))
        assert ss.get_action_count('deploy') == 0

    def test_deny_tool_exception_has_correct_call_id(self) -> None:
        """ToolException call_id matches the FunctionCall id."""
        handler = GovernanceHandler(
            AlwaysDenyEngine(), session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
        )
        with pytest.raises(ToolException) as exc_info:
            _run_on_send(handler, _make_function_call(call_id='call-xyz'))
        assert exc_info.value.call_id == 'call-xyz'


# ---------------------------------------------------------------------------
# TestGovernanceHandlerEscalate
# ---------------------------------------------------------------------------


class TestGovernanceHandlerEscalate:
    """Tests for 'escalate' decision handling."""

    def test_escalate_raises_tool_exception(self) -> None:
        """Escalate decision raises ToolException."""
        handler = GovernanceHandler(
            AlwaysEscalateEngine(), session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
        )
        with pytest.raises(ToolException) as exc_info:
            _run_on_send(handler, _make_function_call())
        assert ESCALATED_PREFIX in exc_info.value.content

    def test_escalate_includes_pending_approval(self) -> None:
        """Escalate ToolException includes 'pending approval'."""
        handler = GovernanceHandler(
            AlwaysEscalateEngine(), session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
        )
        with pytest.raises(ToolException) as exc_info:
            _run_on_send(handler, _make_function_call())
        assert 'pending approval' in exc_info.value.content

    def test_escalate_does_not_increment_action_count(self) -> None:
        """Escalate does NOT update session state."""
        ss = SessionState()
        handler = GovernanceHandler(
            AlwaysEscalateEngine(), session_state=ss,
            time_provider=lambda: FIXED_TIME,
        )
        with pytest.raises(ToolException):
            _run_on_send(handler, _make_function_call(name='deploy'))
        assert ss.get_action_count('deploy') == 0


# ---------------------------------------------------------------------------
# TestGovernanceHandlerFailClose
# ---------------------------------------------------------------------------


class TestGovernanceHandlerFailClose:
    """Tests for fail-close behavior."""

    def test_engine_error_triggers_fail_close(self) -> None:
        """Engine raising RuntimeError → fail-close deny via ToolException."""
        handler = GovernanceHandler(
            ExplodingEngine(), session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
        )
        with pytest.raises(ToolException) as exc_info:
            _run_on_send(handler, _make_function_call())
        assert BLOCKED_PREFIX in exc_info.value.content
        assert FAIL_CLOSE_MESSAGE in exc_info.value.content

    def test_fail_close_does_not_increment_state(self) -> None:
        """Fail-close deny does NOT update session state."""
        ss = SessionState()
        handler = GovernanceHandler(
            ExplodingEngine(), session_state=ss,
            time_provider=lambda: FIXED_TIME,
        )
        with pytest.raises(ToolException):
            _run_on_send(handler, _make_function_call(name='deploy'))
        assert ss.get_action_count('deploy') == 0
        assert ss.get_delegation_depth() == 0

    def test_enforcement_crash_triggers_fail_close_and_blocks_tool(self, monkeypatch) -> None:
        """Enforcement crash (non-ToolException) fails closed, blocks tool, count unchanged."""
        ss = SessionState()
        handler = GovernanceHandler(
            AlwaysAllowEngine(), session_state=ss,
            time_provider=lambda: FIXED_TIME,
        )

        def exploding_handle_decision(*args, **kwargs):
            raise RuntimeError("Enforcement subsystem crashed")

        monkeypatch.setattr("governance.handler.handle_decision", exploding_handle_decision)

        tool_executed = False
        with pytest.raises(ToolException) as exc_info:
            _run_on_send(handler, _make_function_call(name='deploy'))
            tool_executed = True

        assert tool_executed is False
        assert BLOCKED_PREFIX in exc_info.value.content
        assert FAIL_CLOSE_MESSAGE in exc_info.value.content
        # Action count must NOT change
        assert ss.get_action_count('deploy') == 0

    def test_enforcement_crash_audit_ledger_and_broadcast_event_match(
        self, monkeypatch, caplog
    ) -> None:
        """On enforcement crash, audit ledger and broadcast event reflect fail-close deny."""
        events = []
        ss = SessionState()
        handler = GovernanceHandler(
            AlwaysAllowEngine(), session_state=ss,
            time_provider=lambda: FIXED_TIME,
            event_listener=events.append,
        )

        def exploding_handle_decision(*args, **kwargs):
            raise RuntimeError("Enforcement subsystem crashed")

        monkeypatch.setattr("governance.handler.handle_decision", exploding_handle_decision)

        with caplog.at_level(logging.INFO, logger="rge.audit"):
            with pytest.raises(ToolException):
                _run_on_send(handler, _make_function_call(name='deploy'))

        # Broadcast event must reflect final fail-close deny
        assert len(events) == 1
        assert events[0]["decision"] == "deny"
        assert events[0]["rule_id"] == "default"
        assert events[0]["message"] == FAIL_CLOSE_MESSAGE

        # Audit ledger must reflect final fail-close deny (not allow)
        audit_records = [
            json.loads(r.message) for r in caplog.records
            if r.name == "rge.audit"
        ]
        assert len(audit_records) == 1
        assert audit_records[0]["decision"] == "deny"
        assert audit_records[0]["message"] == FAIL_CLOSE_MESSAGE

        # Audit record decision matches broadcast event decision exactly
        assert audit_records[0]["decision"] == events[0]["decision"]

    def test_deny_and_escalate_never_converted_to_fail_close_fault(self) -> None:
        """Deny and escalate exceptions are caught as ToolException, not broad Exception."""
        ss = SessionState()

        # 1. Deny path
        deny_handler = GovernanceHandler(
            AlwaysDenyEngine(), session_state=ss,
            time_provider=lambda: FIXED_TIME,
        )
        with pytest.raises(ToolException) as deny_info:
            _run_on_send(deny_handler, _make_function_call())
        assert BLOCKED_PREFIX in deny_info.value.content
        assert "Access denied by policy" in deny_info.value.content
        assert FAIL_CLOSE_MESSAGE not in deny_info.value.content

        # 2. Escalate path
        esc_handler = GovernanceHandler(
            AlwaysEscalateEngine(), session_state=ss,
            time_provider=lambda: FIXED_TIME,
        )
        with pytest.raises(ToolException) as esc_info:
            _run_on_send(esc_handler, _make_function_call())
        assert ESCALATED_PREFIX in esc_info.value.content
        assert "Requires supervisor approval" in esc_info.value.content
        assert FAIL_CLOSE_MESSAGE not in esc_info.value.content


# ---------------------------------------------------------------------------
# TestGovernanceHandlerExtraction
# ---------------------------------------------------------------------------


class TestGovernanceHandlerExtraction:
    """Tests for field extraction (agent_id, action, resource)."""

    def test_agent_id_from_sender_type(self) -> None:
        """agent_id is extracted from message_context.sender.type."""
        engine = RecordingEngine()
        handler = GovernanceHandler(
            engine, session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
        )
        mc = _make_message_context(sender_type='SecurityAgent')
        _run_on_send(handler, _make_function_call(), message_context=mc)
        assert engine.last_query is not None
        assert engine.last_query.agent_id == 'SecurityAgent'

    def test_action_from_function_call_name(self) -> None:
        """action is extracted from FunctionCall.name."""
        engine = RecordingEngine()
        handler = GovernanceHandler(
            engine, session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
        )
        _run_on_send(handler, _make_function_call(name='transferFunds'))
        assert engine.last_query is not None
        assert engine.last_query.action == 'transferFunds'

    def test_resource_from_arguments_json(self) -> None:
        """resource is extracted from arguments JSON 'resource' key."""
        engine = RecordingEngine()
        handler = GovernanceHandler(
            engine, session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
        )
        msg = _make_function_call(arguments={'resource': 'AccountB'})
        _run_on_send(handler, msg)
        assert engine.last_query is not None
        assert engine.last_query.resource == 'AccountB'

    def test_missing_resource_defaults_to_any(self) -> None:
        """Missing 'resource' in arguments → default 'ANY'."""
        engine = RecordingEngine()
        handler = GovernanceHandler(
            engine, session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
        )
        msg = _make_function_call(arguments={'amount': 1000})
        _run_on_send(handler, msg)
        assert engine.last_query is not None
        assert engine.last_query.resource == 'ANY'

    def test_resource_resolver_supplied(self) -> None:
        """Missing 'resource' in arguments uses injected resolver default."""
        engine = RecordingEngine()
        resolver = lambda action: "ProductionCache" if action == "purge_cache" else None
        handler = GovernanceHandler(
            engine, session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
            resource_default_resolver=resolver,
        )
        msg = _make_function_call(name='purge_cache', arguments={})
        _run_on_send(handler, msg)
        assert engine.last_query is not None
        assert engine.last_query.resource == 'ProductionCache'

    def test_resource_resolver_absent(self) -> None:
        """When resolver is absent (None), missing resource stays 'ANY'."""
        engine = RecordingEngine()
        handler = GovernanceHandler(
            engine, session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
            resource_default_resolver=None,
        )
        msg = _make_function_call(name='purge_cache', arguments={})
        _run_on_send(handler, msg)
        assert engine.last_query is not None
        assert engine.last_query.resource == 'ANY'

    def test_resource_resolver_tool_not_in_resolver(self) -> None:
        """When action returns None from resolver, missing resource stays 'ANY'."""
        engine = RecordingEngine()
        resolver = lambda action: "ProductionCache" if action == "purge_cache" else None
        handler = GovernanceHandler(
            engine, session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
            resource_default_resolver=resolver,
        )
        msg = _make_function_call(name='restart_pod', arguments={})
        _run_on_send(handler, msg)
        assert engine.last_query is not None
        assert engine.last_query.resource == 'ANY'

    def test_explicit_resource_overrides_resolver(self) -> None:
        """Explicit 'resource' in arguments overrides resolver default."""
        engine = RecordingEngine()
        resolver = lambda action: "ProductionCache" if action == "purge_cache" else None
        handler = GovernanceHandler(
            engine, session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
            resource_default_resolver=resolver,
        )
        msg = _make_function_call(name='purge_cache', arguments={'resource': 'CustomCache'})
        _run_on_send(handler, msg)
        assert engine.last_query is not None
        assert engine.last_query.resource == 'CustomCache'

    @pytest.mark.parametrize("fallback_key,val", [
        ("target", "TargetSystem"),
        ("server", "DbServer01"),
        ("account_id", "ACCT-9921"),
        ("environment", "StagingEnv"),
    ])
    def test_resource_extracted_from_fallback_keys(self, fallback_key: str, val: str) -> None:
        """Resource is extracted from target/server/account_id/environment when 'resource' key is absent."""
        engine = RecordingEngine()
        handler = GovernanceHandler(
            engine, session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
        )
        msg = _make_function_call(arguments={fallback_key: val})
        _run_on_send(handler, msg)
        assert engine.last_query is not None
        assert engine.last_query.resource == val



    def test_none_sender_fails_closed(self) -> None:
        """None sender → fail-closed ToolException (deny)."""
        engine = RecordingEngine()
        handler = GovernanceHandler(
            engine, session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
        )
        mc = MessageContext(
            sender=None,
            topic_id=None,
            is_rpc=True,
            cancellation_token=MagicMock(),
            message_id='msg-no-sender',
        )
        with pytest.raises(ToolException) as exc_info:
            _run_on_send(handler, _make_function_call(), message_context=mc)
        assert BLOCKED_PREFIX in exc_info.value.content
        assert FAIL_CLOSE_MESSAGE in exc_info.value.content
        assert engine.last_query is None

    def test_unknown_sender_type_fails_closed(self) -> None:
        """Sender with type 'unknown' → fail-closed ToolException (deny)."""
        engine = RecordingEngine()
        handler = GovernanceHandler(
            engine, session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
        )
        mc = _make_message_context(sender_type='unknown')
        with pytest.raises(ToolException) as exc_info:
            _run_on_send(handler, _make_function_call(), message_context=mc)
        assert BLOCKED_PREFIX in exc_info.value.content
        assert FAIL_CLOSE_MESSAGE in exc_info.value.content
        assert engine.last_query is None


# ===========================================================================
# 8. Event Listener Callback Tests (Phase 7.4)
# ===========================================================================


class TestGovernanceHandlerEventListener:
    """Validate optional event_listener parameter in GovernanceHandler."""

    def test_listener_called_on_allow(self) -> None:
        events = []
        state = SessionState()
        state.increment_action("deploy")
        state.set_approval("SupervisorAgent", True)
        handler = GovernanceHandler(
            AlwaysAllowEngine(),
            session_state=state,
            time_provider=lambda: FIXED_TIME,
            event_listener=events.append,
        )

        msg = _make_function_call(name="deploy", arguments={"resource": "ProdCluster"})
        res = _run_on_send(handler, msg)
        assert res == msg

        assert len(events) == 1
        ev = events[0]
        assert ev["agent_id"] == "DeveloperAgent"
        assert ev["action"] == "deploy"
        assert ev["resource"] == "ProdCluster"
        assert ev["decision"] == "allow"
        assert ev["rule_id"] == "rule-1"
        assert ev["message"] == "Allowed"
        assert isinstance(ev["latency_ms"], float)
        assert ev["latency_ms"] >= 0

        # Snapshot checks
        snap = ev["state_snapshot"]
        assert snap["action_counts"]["deploy"] >= 1
        assert snap["approval_state"]["SupervisorAgent"] is True
        assert snap["delegation_depth"] == 0

    def test_listener_called_on_deny(self) -> None:
        events = []
        handler = GovernanceHandler(
            AlwaysDenyEngine(),
            session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
            event_listener=events.append,
        )

        msg = _make_function_call(name="write_file", arguments={"resource": "secret.key"})
        with pytest.raises(ToolException):
            _run_on_send(handler, msg)

        # Event listener must have fired before ToolException was raised
        assert len(events) == 1
        ev = events[0]
        assert ev["decision"] == "deny"
        assert ev["rule_id"] == "rule-2"
        assert "denied" in ev["message"]

    def test_listener_called_on_escalate(self) -> None:
        events = []
        handler = GovernanceHandler(
            AlwaysEscalateEngine(),
            session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
            event_listener=events.append,
        )

        msg = _make_function_call(name="transfer_funds", arguments={"resource": "Acct99"})
        with pytest.raises(ToolException):
            _run_on_send(handler, msg)

        assert len(events) == 1
        ev = events[0]
        assert ev["decision"] == "escalate"
        assert ev["rule_id"] == "rule-3"

    def test_listener_async_callable(self) -> None:
        events = []

        async def async_cb(payload: dict) -> None:
            await asyncio.sleep(0.001)
            events.append(payload)

        handler = GovernanceHandler(
            AlwaysAllowEngine(),
            session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
            event_listener=async_cb,
        )

        msg = _make_function_call()
        _run_on_send(handler, msg)

        assert len(events) == 1
        assert events[0]["decision"] == "allow"

    def test_listener_exception_does_not_break_governance_allow(self) -> None:
        def broken_cb(payload: dict) -> None:
            raise RuntimeError("WebSocket crashed")

        handler = GovernanceHandler(
            AlwaysAllowEngine(),
            session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
            event_listener=broken_cb,
        )

        msg = _make_function_call()
        # Should not raise RuntimeError from listener
        res = _run_on_send(handler, msg)
        assert res == msg

    def test_listener_exception_does_not_break_governance_deny(self) -> None:
        def broken_cb(payload: dict) -> None:
            raise RuntimeError("WebSocket crashed")

        handler = GovernanceHandler(
            AlwaysDenyEngine(),
            session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
            event_listener=broken_cb,
        )

        msg = _make_function_call()
        # Governance ToolException must still be raised normally
        with pytest.raises(ToolException):
            _run_on_send(handler, msg)

    def test_listener_default_rule_id_when_policy_ids_empty(self) -> None:
        events = []
        handler = GovernanceHandler(
            RecordingEngine(),  # returns empty policy_ids
            session_state=SessionState(),
            time_provider=lambda: FIXED_TIME,
            event_listener=events.append,
        )

        _run_on_send(handler, _make_function_call())
        assert len(events) == 1
        assert events[0]["rule_id"] == "default"


# ===========================================================================
# 9. Evaluated State Payload Tests (Step 2b)
# ===========================================================================


class TestEvaluatedStateInEventPayload:
    """Tests for evaluated_state vs state_snapshot in event payloads."""

    def test_evaluated_state_allow_old_count_vs_incremented_snapshot(self) -> None:
        """ALLOW: evaluated_state has old count (0), state_snapshot has incremented count (1)."""
        events = []
        ss = SessionState()
        handler = GovernanceHandler(
            AlwaysAllowEngine(), session_state=ss,
            time_provider=lambda: FIXED_TIME,
            event_listener=events.append,
        )
        _run_on_send(handler, _make_function_call(name="deploy"))

        assert len(events) == 1
        ev = events[0]
        assert ev["decision"] == "allow"
        assert ev["evaluated_state"]["action_counts"].get("deploy", 0) == 0
        assert ev["state_snapshot"]["action_counts"]["deploy"] == 1

    def test_evaluated_state_deny_equal_counts(self) -> None:
        """DENY: evaluated_state and state_snapshot have equal counts."""
        events = []
        ss = SessionState()
        ss.increment_action("deploy")
        ss.increment_action("deploy")
        handler = GovernanceHandler(
            AlwaysDenyEngine(), session_state=ss,
            time_provider=lambda: FIXED_TIME,
            event_listener=events.append,
        )
        with pytest.raises(ToolException):
            _run_on_send(handler, _make_function_call(name="deploy"))

        assert len(events) == 1
        ev = events[0]
        assert ev["decision"] == "deny"
        assert ev["evaluated_state"]["action_counts"]["deploy"] == 2
        assert ev["state_snapshot"]["action_counts"]["deploy"] == 2

    def test_evaluated_state_escalate_equal_counts(self) -> None:
        """ESCALATE: evaluated_state and state_snapshot have equal counts."""
        events = []
        ss = SessionState()
        ss.increment_action("issue_refund")
        handler = GovernanceHandler(
            AlwaysEscalateEngine(), session_state=ss,
            time_provider=lambda: FIXED_TIME,
            event_listener=events.append,
        )
        with pytest.raises(ToolException):
            _run_on_send(handler, _make_function_call(name="issue_refund"))

        assert len(events) == 1
        ev = events[0]
        assert ev["decision"] == "escalate"
        assert ev["evaluated_state"]["action_counts"]["issue_refund"] == 1
        assert ev["state_snapshot"]["action_counts"]["issue_refund"] == 1


class TestHandlerAuditRecordAndExtractionHardening:
    def test_on_send_none_and_empty_arguments(self) -> None:
        handler = GovernanceHandler(AlwaysAllowEngine(), session_state=SessionState())
        fc1 = FunctionCall(id="c1", name="deploy", arguments=None)
        res1 = _run_on_send(handler, fc1)
        assert res1 is not None
        assert handler.last_query is not None
        assert handler.last_query.resource == "ANY"

        fc2 = FunctionCall(id="c2", name="deploy", arguments="")
        res2 = _run_on_send(handler, fc2)
        assert res2 is not None
        assert handler.last_query is not None
        assert handler.last_query.resource == "ANY"

    def test_on_send_resource_keys_custom_binding_and_fallback(self) -> None:
        handler = GovernanceHandler(
            AlwaysAllowEngine(),
            session_state=SessionState(),
            resource_keys={"deploy": ("server",)},
        )
        fc1 = FunctionCall(id="c1", name="deploy", arguments='{"server": "staging-01", "environment": "staging"}')
        _run_on_send(handler, fc1)
        assert handler.last_query is not None
        assert handler.last_query.resource == "staging-01"

        fc2 = FunctionCall(id="c2", name="transferFunds", arguments='{"resource": "AccountB", "amount": 500}')
        _run_on_send(handler, fc2)
        assert handler.last_query is not None
        assert handler.last_query.resource == "AccountB"

    def test_on_send_event_listener_rule_id_single_policy(self) -> None:
        events = []
        handler = GovernanceHandler(
            AlwaysDenyEngine(),
            session_state=SessionState(),
            event_listener=events.append,
        )
        with pytest.raises(ToolException):
            _run_on_send(handler, FunctionCall(id="c1", name="deploy", arguments='{"resource": "ProductionSystem"}'))
        assert len(events) == 1
        assert events[0]["rule_id"] == "rule-2"

    def test_on_send_int_and_null_resource_coercion(self) -> None:
        from agsl.engine import PolicyEngine
        engine = PolicyEngine(rules=[])
        handler = GovernanceHandler(engine, session_state=SessionState())
        fc1 = FunctionCall(id="c1", name="deploy", arguments='{"resource": 9999}')
        _run_on_send(handler, fc1)
        assert handler.last_query is not None
        assert handler.last_query.resource == "9999"

        fc2 = FunctionCall(id="c2", name="queryStatus", arguments='{"resource": null}')
        _run_on_send(handler, fc2)
        assert handler.last_query is not None
        assert handler.last_query.resource == "ANY"


