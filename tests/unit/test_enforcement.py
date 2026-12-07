"""
Unit tests for governance/enforcement.py — the enforcement layer.

Tests cover:
- handle_decision() for allow, deny, escalate, and unknown decisions
- State mutations on allow (action counts, delegation depth)
- No state mutation on deny/escalate
- notify_supervisor() escalation queue recording and audit logging
- fail_close_decision() factory

OWNERSHIP: Member 2 (Runtime Track).
"""

from __future__ import annotations

import json
import logging

import pytest

from autogen_core import FunctionCall
from autogen_core.tool_agent import ToolException

from governance.enforcement import (
    fail_close_decision,
    handle_decision,
    notify_supervisor,
)
from governance.state import SessionState
from shared.config import (
    AUDIT_LOGGER_NAME,
    BLOCKED_PREFIX,
    ESCALATED_PREFIX,
    FAIL_CLOSE_MESSAGE,
)
from shared.exceptions import EnforcementError
from shared.models import PolicyDecision, PolicyQuery, make_default_context


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


def _make_function_call(
    call_id: str = 'call-001',
    name: str = 'deploy',
    arguments: dict | None = None,
) -> FunctionCall:
    """Create a FunctionCall with controlled values."""
    if arguments is None:
        arguments = {'resource': 'ProductionSystem'}
    return FunctionCall(id=call_id, name=name, arguments=json.dumps(arguments))


def _make_query(
    agent_id: str = 'DeveloperAgent',
    action: str = 'deploy',
    resource: str = 'ProductionSystem',
) -> PolicyQuery:
    """Create a PolicyQuery with controlled values."""
    return PolicyQuery(
        agent_id=agent_id,
        action=action,
        resource=resource,
        context=make_default_context(),
    )


ALLOW_DECISION = PolicyDecision(
    decision='allow', policy_ids=['rule-1'], message='Allowed',
)
DENY_DECISION = PolicyDecision(
    decision='deny', policy_ids=['rule-2'], message='Access denied by policy',
)
ESCALATE_DECISION = PolicyDecision(
    decision='escalate', policy_ids=['rule-3'],
    message='Requires supervisor approval',
)


# ---------------------------------------------------------------------------
# TestHandleDecisionAllow
# ---------------------------------------------------------------------------


class TestHandleDecisionAllow:
    """Tests for allow decision enforcement."""

    def test_allow_returns_message_unchanged(self) -> None:
        """Allow decision returns the original FunctionCall."""
        ss = SessionState()
        msg = _make_function_call()
        result = handle_decision(ALLOW_DECISION, msg, session_state=ss)
        assert result is msg

    def test_allow_increments_action_count(self) -> None:
        """Allow increments the action count for the function name."""
        ss = SessionState()
        handle_decision(ALLOW_DECISION, _make_function_call(name='deploy'), session_state=ss)
        assert ss.get_action_count('deploy') == 1

    def test_allow_increments_action_count_multiple(self) -> None:
        """Multiple allows accumulate action counts."""
        ss = SessionState()
        for _ in range(3):
            handle_decision(ALLOW_DECISION, _make_function_call(name='deploy'), session_state=ss)
        assert ss.get_action_count('deploy') == 3

    def test_allow_delegation_increments_delegation_depth(self) -> None:
        """Delegation action on allow increments delegation depth."""
        ss = SessionState()
        msg = _make_function_call(name='delegateTask', arguments={'resource': 'Task1'})
        handle_decision(ALLOW_DECISION, msg, session_state=ss)
        assert ss.get_delegation_depth() == 1
        assert ss.get_action_count('delegateTask') == 1

    def test_allow_non_delegation_does_not_increment_depth(self) -> None:
        """Non-delegation action on allow does NOT increment delegation depth."""
        ss = SessionState()
        handle_decision(ALLOW_DECISION, _make_function_call(name='deploy'), session_state=ss)
        assert ss.get_delegation_depth() == 0


# ---------------------------------------------------------------------------
# TestHandleDecisionDeny
# ---------------------------------------------------------------------------


class TestHandleDecisionDeny:
    """Tests for deny decision enforcement."""

    def test_deny_raises_tool_exception(self) -> None:
        """Deny raises ToolException."""
        with pytest.raises(ToolException) as exc_info:
            handle_decision(DENY_DECISION, _make_function_call(), session_state=SessionState())
        assert BLOCKED_PREFIX in exc_info.value.content

    def test_deny_contains_decision_message(self) -> None:
        """ToolException content includes the policy's deny message."""
        with pytest.raises(ToolException) as exc_info:
            handle_decision(DENY_DECISION, _make_function_call(), session_state=SessionState())
        assert 'Access denied by policy' in exc_info.value.content

    def test_deny_has_correct_call_id(self) -> None:
        """ToolException call_id matches the FunctionCall id."""
        with pytest.raises(ToolException) as exc_info:
            handle_decision(DENY_DECISION, _make_function_call(call_id='call-xyz'), session_state=SessionState())
        assert exc_info.value.call_id == 'call-xyz'

    def test_deny_does_not_increment_state(self) -> None:
        """Deny does NOT update session state."""
        ss = SessionState()
        with pytest.raises(ToolException):
            handle_decision(DENY_DECISION, _make_function_call(name='deploy'), session_state=ss)
        assert ss.get_action_count('deploy') == 0
        assert ss.get_delegation_depth() == 0


# ---------------------------------------------------------------------------
# TestHandleDecisionEscalate
# ---------------------------------------------------------------------------


class TestHandleDecisionEscalate:
    """Tests for escalate decision enforcement."""

    def test_escalate_raises_tool_exception(self) -> None:
        """Escalate raises ToolException."""
        with pytest.raises(ToolException) as exc_info:
            handle_decision(
                ESCALATE_DECISION, _make_function_call(),
                query=_make_query(), session_state=SessionState(),
            )
        assert ESCALATED_PREFIX in exc_info.value.content

    def test_escalate_includes_pending_approval(self) -> None:
        """Escalate ToolException includes 'pending approval'."""
        with pytest.raises(ToolException) as exc_info:
            handle_decision(
                ESCALATE_DECISION, _make_function_call(),
                query=_make_query(), session_state=SessionState(),
            )
        assert 'pending approval' in exc_info.value.content

    def test_escalate_adds_to_escalation_queue(self) -> None:
        """Escalate calls notify_supervisor which adds to the escalation queue."""
        ss = SessionState()
        with pytest.raises(ToolException):
            handle_decision(
                ESCALATE_DECISION, _make_function_call(),
                query=_make_query(), session_state=ss,
            )
        assert ss.get_escalation_count() == 1
        entry = ss.get_escalation_queue()[0]
        assert entry['agent_id'] == 'DeveloperAgent'
        assert entry['action'] == 'deploy'
        assert entry['resource'] == 'ProductionSystem'

    def test_escalate_does_not_increment_action_count(self) -> None:
        """Escalate does NOT update action counts."""
        ss = SessionState()
        with pytest.raises(ToolException):
            handle_decision(
                ESCALATE_DECISION, _make_function_call(name='deploy'),
                query=_make_query(), session_state=ss,
            )
        assert ss.get_action_count('deploy') == 0


# ---------------------------------------------------------------------------
# TestHandleDecisionUnknown
# ---------------------------------------------------------------------------


class TestHandleDecisionUnknown:
    """Tests for unknown decision type handling."""

    def test_unknown_decision_raises_enforcement_error(self) -> None:
        """Unknown decision type raises EnforcementError."""
        # Create a decision with a technically valid but unused type
        # by directly setting the field after construction
        decision = PolicyDecision(decision='allow')
        object.__setattr__(decision, 'decision', 'quarantine')
        with pytest.raises(EnforcementError, match='Unknown decision type'):
            handle_decision(decision, _make_function_call(), session_state=SessionState())


# ---------------------------------------------------------------------------
# TestNotifySupervisor
# ---------------------------------------------------------------------------


class TestNotifySupervisor:
    """Tests for notify_supervisor()."""

    def test_adds_entry_to_escalation_queue(self) -> None:
        """notify_supervisor adds an entry to the escalation queue."""
        ss = SessionState()
        notify_supervisor(_make_query(), ESCALATE_DECISION, session_state=ss)
        assert ss.get_escalation_count() == 1

    def test_entry_contains_correct_fields(self) -> None:
        """Escalation entry has all required fields."""
        ss = SessionState()
        query = _make_query(agent_id='FinanceAgent', action='transferFunds', resource='AccountB')
        notify_supervisor(query, ESCALATE_DECISION, session_state=ss)
        entry = ss.get_escalation_queue()[0]
        assert entry['agent_id'] == 'FinanceAgent'
        assert entry['action'] == 'transferFunds'
        assert entry['resource'] == 'AccountB'
        assert entry['policy_ids'] == ['rule-3']
        assert entry['message'] == 'Requires supervisor approval'
        assert 'timestamp' in entry

    def test_logs_at_warning_level(self, caplog) -> None:
        """notify_supervisor logs at WARNING level via audit logger."""
        ss = SessionState()
        with caplog.at_level(logging.WARNING, logger=AUDIT_LOGGER_NAME):
            notify_supervisor(_make_query(), ESCALATE_DECISION, session_state=ss)
        assert any('ESCALATION' in record.message for record in caplog.records)

    def test_multiple_escalations_accumulate(self) -> None:
        """Multiple escalations accumulate in the queue."""
        ss = SessionState()
        for i in range(3):
            notify_supervisor(
                _make_query(agent_id=f'Agent{i}'),
                ESCALATE_DECISION, session_state=ss,
            )
        assert ss.get_escalation_count() == 3


# ---------------------------------------------------------------------------
# TestFailCloseDecision
# ---------------------------------------------------------------------------


class TestFailCloseDecision:
    """Tests for fail_close_decision()."""

    def test_returns_deny_decision(self) -> None:
        """fail_close_decision returns a deny decision."""
        d = fail_close_decision()
        assert d.decision == 'deny'

    def test_has_fail_close_message(self) -> None:
        """fail_close_decision includes the standard FAIL_CLOSE_MESSAGE."""
        d = fail_close_decision()
        assert d.message == FAIL_CLOSE_MESSAGE

    def test_has_empty_policy_ids(self) -> None:
        """fail_close_decision has no policy IDs (no rule fired)."""
        d = fail_close_decision()
        assert d.policy_ids == []
