"""
Unit tests for governance/context.py — the GovernanceContext builder.

Tests cover:
- Default value population
- Timestamp resolution (TimeProvider injection, callable, fallback to UTC)
- risk_score extraction from FunctionCall arguments JSON with clamping
- Session state snapshot reads (approval_state, action_counts, delegation_depth)
- Sender metadata in extra dict
- Error handling (invalid JSON, None sender, non-callable time_provider)

OWNERSHIP: Member 2 (Runtime Track).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from autogen_core import AgentId, FunctionCall, MessageContext

from governance.context import build_context
from governance.state import SessionState
from shared.config import DEFAULT_RISK_SCORE, MAX_RISK_SCORE
from shared.exceptions import ContextBuildError


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


def _make_message_context(
    sender_type: str = 'DeveloperAgent',
    sender_key: str = 'default',
    message_id: str = 'msg-001',
) -> MessageContext:
    """Create a MessageContext with controlled values."""
    sender = AgentId(type=sender_type, key=sender_key)
    # MessageContext is a dataclass — construct with required fields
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
    arguments: dict | str | None = None,
) -> FunctionCall:
    """Create a FunctionCall with controlled values."""
    if arguments is None:
        args_str = json.dumps({'resource': 'ProductionSystem'})
    elif isinstance(arguments, dict):
        args_str = json.dumps(arguments)
    else:
        args_str = arguments
    return FunctionCall(id=call_id, name=name, arguments=args_str)


FIXED_TIME = datetime(2026, 8, 16, 12, 0, 0, tzinfo=timezone.utc)


class MockTimeProvider:
    """Member 3-style time provider with get_now() method."""

    def __init__(self, fixed_time: datetime = FIXED_TIME) -> None:
        self._fixed_time = fixed_time

    def get_now(self) -> datetime:
        return self._fixed_time


# ---------------------------------------------------------------------------
# TestBuildContextBasic — default values and basic field population
# ---------------------------------------------------------------------------


class TestBuildContextBasic:
    """Tests for basic context building with default values."""

    def test_returns_governance_context_with_all_keys(self) -> None:
        """Verify the returned dict has exactly the expected keys."""
        ctx = build_context(
            _make_message_context(),
            _make_function_call(),
            session_state=SessionState(),
        )
        expected_keys = {
            'timestamp', 'risk_score', 'approval_state',
            'delegation_depth', 'action_counts', 'extra',
        }
        assert set(ctx.keys()) == expected_keys

    def test_timestamp_from_time_provider_get_now(self) -> None:
        """TimeProvider with get_now() method is used for timestamp."""
        provider = MockTimeProvider(FIXED_TIME)
        ctx = build_context(
            _make_message_context(),
            _make_function_call(),
            time_provider=provider,
            session_state=SessionState(),
        )
        assert ctx['timestamp'] == FIXED_TIME

    def test_timestamp_from_callable(self) -> None:
        """A plain callable time provider is supported."""
        ctx = build_context(
            _make_message_context(),
            _make_function_call(),
            time_provider=lambda: FIXED_TIME,
            session_state=SessionState(),
        )
        assert ctx['timestamp'] == FIXED_TIME

    def test_timestamp_defaults_to_utc_when_no_provider(self) -> None:
        """Without a time_provider, timestamp defaults to UTC now."""
        before = datetime.now(timezone.utc)
        ctx = build_context(
            _make_message_context(),
            _make_function_call(),
            session_state=SessionState(),
        )
        after = datetime.now(timezone.utc)
        assert before <= ctx['timestamp'] <= after

    def test_sender_metadata_in_extra(self) -> None:
        """Extra dict contains sender and message_id."""
        ctx = build_context(
            _make_message_context(sender_type='SecurityAgent', message_id='msg-42'),
            _make_function_call(),
            session_state=SessionState(),
        )
        extra = ctx['extra']
        assert 'SecurityAgent' in extra['sender']
        assert extra['message_id'] == 'msg-42'


# ---------------------------------------------------------------------------
# TestBuildContextRiskScore — risk_score extraction and clamping
# ---------------------------------------------------------------------------


class TestBuildContextRiskScore:
    """Tests for risk_score extraction from FunctionCall arguments."""

    def test_risk_score_extracted_from_arguments(self) -> None:
        """risk_score is read from the arguments JSON."""
        msg = _make_function_call(arguments={'resource': 'DB', 'risk_score': 75.0})
        ctx = build_context(
            _make_message_context(), msg, session_state=SessionState(),
        )
        assert ctx['risk_score'] == 75.0

    def test_risk_score_clamped_to_max(self) -> None:
        """risk_score > 100 is clamped to MAX_RISK_SCORE."""
        msg = _make_function_call(arguments={'risk_score': 150.0})
        ctx = build_context(
            _make_message_context(), msg, session_state=SessionState(),
        )
        assert ctx['risk_score'] == MAX_RISK_SCORE

    def test_risk_score_clamped_to_min(self) -> None:
        """risk_score < 0 is clamped to 0.0."""
        msg = _make_function_call(arguments={'risk_score': -10.0})
        ctx = build_context(
            _make_message_context(), msg, session_state=SessionState(),
        )
        assert ctx['risk_score'] == 0.0

    def test_missing_risk_score_defaults_to_zero(self) -> None:
        """No risk_score in arguments → DEFAULT_RISK_SCORE (0.0)."""
        msg = _make_function_call(arguments={'resource': 'DB'})
        ctx = build_context(
            _make_message_context(), msg, session_state=SessionState(),
        )
        assert ctx['risk_score'] == DEFAULT_RISK_SCORE

    def test_non_numeric_risk_score_defaults_to_zero(self) -> None:
        """Non-numeric risk_score → DEFAULT_RISK_SCORE (0.0)."""
        msg = _make_function_call(arguments={'risk_score': 'high'})
        ctx = build_context(
            _make_message_context(), msg, session_state=SessionState(),
        )
        assert ctx['risk_score'] == DEFAULT_RISK_SCORE


# ---------------------------------------------------------------------------
# TestBuildContextState — session state reads
# ---------------------------------------------------------------------------


class TestBuildContextState:
    """Tests for session state snapshot in context."""

    def test_approval_state_from_session(self) -> None:
        """approval_state is read from the provided SessionState."""
        ss = SessionState()
        ss.set_approval('ManagerAgent', True)
        ctx = build_context(
            _make_message_context(), _make_function_call(), session_state=ss,
        )
        assert ctx['approval_state'] == {'ManagerAgent': True}

    def test_action_counts_from_session(self) -> None:
        """action_counts is read from the provided SessionState."""
        ss = SessionState()
        ss.increment_action('deploy')
        ss.increment_action('deploy')
        ctx = build_context(
            _make_message_context(), _make_function_call(), session_state=ss,
        )
        assert ctx['action_counts'] == {'deploy': 2}

    def test_delegation_depth_from_session(self) -> None:
        """delegation_depth is read from the provided SessionState."""
        ss = SessionState()
        ss.increment_delegation()
        ss.increment_delegation()
        ctx = build_context(
            _make_message_context(), _make_function_call(), session_state=ss,
        )
        assert ctx['delegation_depth'] == 2

    def test_empty_session_state_defaults(self) -> None:
        """Fresh SessionState → empty approval, counts, zero delegation."""
        ss = SessionState()
        ctx = build_context(
            _make_message_context(), _make_function_call(), session_state=ss,
        )
        assert ctx['approval_state'] == {}
        assert ctx['action_counts'] == {}
        assert ctx['delegation_depth'] == 0


# ---------------------------------------------------------------------------
# TestBuildContextErrors — graceful error handling
# ---------------------------------------------------------------------------


class TestBuildContextErrors:
    """Tests for error handling in context building."""

    def test_invalid_json_arguments_handled_gracefully(self) -> None:
        """Invalid JSON in arguments → default risk_score, no crash."""
        msg = _make_function_call(arguments='not-valid-json{{{')
        ctx = build_context(
            _make_message_context(), msg, session_state=SessionState(),
        )
        assert ctx['risk_score'] == DEFAULT_RISK_SCORE

    def test_none_sender_handled_gracefully(self) -> None:
        """None sender → 'unknown' in extra['sender']."""
        mc = MessageContext(
            sender=None,
            topic_id=None,
            is_rpc=True,
            cancellation_token=MagicMock(),
            message_id='msg-no-sender',
        )
        ctx = build_context(mc, _make_function_call(), session_state=SessionState())
        assert ctx['extra']['sender'] == 'unknown'

    def test_empty_arguments_string(self) -> None:
        """Empty arguments string → default risk_score, no crash."""
        msg = FunctionCall(id='call-001', name='deploy', arguments='')
        ctx = build_context(
            _make_message_context(), msg, session_state=SessionState(),
        )
        assert ctx['risk_score'] == DEFAULT_RISK_SCORE

    def test_non_callable_time_provider_raises_context_build_error(self) -> None:
        """Non-callable, non-get_now time provider → ContextBuildError."""
        with pytest.raises(ContextBuildError, match='time_provider must have'):
            build_context(
                _make_message_context(),
                _make_function_call(),
                time_provider=42,  # not callable, no get_now()
                session_state=SessionState(),
            )


# ---------------------------------------------------------------------------
# TestTimeProvider — time provider integration
# ---------------------------------------------------------------------------


class TestTimeProvider:
    """Tests for TimeProvider integration."""

    def test_get_now_method_is_preferred_over_callable(self) -> None:
        """If the object has get_now() AND is callable, get_now() wins."""
        class DualProvider:
            def get_now(self) -> datetime:
                return FIXED_TIME

            def __call__(self) -> datetime:
                return datetime(2000, 1, 1, tzinfo=timezone.utc)

        ctx = build_context(
            _make_message_context(),
            _make_function_call(),
            time_provider=DualProvider(),
            session_state=SessionState(),
        )
        assert ctx['timestamp'] == FIXED_TIME

    def test_list_argument_in_json_ignored(self) -> None:
        """JSON array arguments are treated as empty dict (no risk_score)."""
        msg = FunctionCall(
            id='call-001', name='deploy', arguments='[1, 2, 3]',
        )
        ctx = build_context(
            _make_message_context(), msg, session_state=SessionState(),
        )
        assert ctx['risk_score'] == DEFAULT_RISK_SCORE
