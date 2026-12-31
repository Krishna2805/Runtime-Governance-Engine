"""
Unit tests for shared/models.py — Data model validation.

Tests cover:
1. PolicyQuery validates non-empty agent_id, action, resource
2. PolicyDecision validates decision is one of allow/deny/escalate
3. make_default_context validates keys and clamps risk_score
4. Custom exception hierarchy works correctly
"""

import pytest

from shared.exceptions import GovernanceError, ValidationError
from shared.models import (
    PolicyDecision,
    PolicyQuery,
    make_default_context,
)


# ======================================================================
# PolicyQuery Validation
# ======================================================================

class TestPolicyQueryValidation:
    """Tests that PolicyQuery rejects invalid inputs at construction time."""

    def _make_ctx(self):
        return make_default_context()

    def test_valid_query_accepted(self):
        ctx = self._make_ctx()
        q = PolicyQuery('DevOpsAgent', 'deploy', 'ProductionSystem', ctx)
        assert q.agent_id == 'DevOpsAgent'
        assert q.action == 'deploy'
        assert q.resource == 'ProductionSystem'

    def test_empty_agent_id_rejected(self):
        with pytest.raises(ValidationError, match='agent_id'):
            PolicyQuery('', 'deploy', 'ProdServer', self._make_ctx())

    def test_blank_agent_id_rejected(self):
        with pytest.raises(ValidationError, match='agent_id'):
            PolicyQuery('   ', 'deploy', 'ProdServer', self._make_ctx())

    def test_empty_action_rejected(self):
        with pytest.raises(ValidationError, match='action'):
            PolicyQuery('Agent1', '', 'ProdServer', self._make_ctx())

    def test_blank_action_rejected(self):
        with pytest.raises(ValidationError, match='action'):
            PolicyQuery('Agent1', '\t\n', 'ProdServer', self._make_ctx())

    def test_empty_resource_rejected(self):
        with pytest.raises(ValidationError, match='resource'):
            PolicyQuery('Agent1', 'deploy', '', self._make_ctx())

    def test_non_string_agent_id_rejected(self):
        with pytest.raises(ValidationError):
            PolicyQuery(123, 'deploy', 'ProdServer', self._make_ctx())  # type: ignore

    def test_none_action_rejected(self):
        with pytest.raises(ValidationError):
            PolicyQuery('Agent1', None, 'ProdServer', self._make_ctx())  # type: ignore


# ======================================================================
# PolicyDecision Validation
# ======================================================================

class TestPolicyDecisionValidation:
    """Tests that PolicyDecision validates the decision literal at runtime."""

    def test_allow_accepted(self):
        d = PolicyDecision(decision='allow')
        assert d.decision == 'allow'

    def test_deny_accepted(self):
        d = PolicyDecision(decision='deny', policy_ids=['R1'], message='Blocked')
        assert d.decision == 'deny'
        assert d.policy_ids == ['R1']

    def test_escalate_accepted(self):
        d = PolicyDecision(decision='escalate')
        assert d.decision == 'escalate'

    def test_invalid_decision_rejected(self):
        with pytest.raises(ValidationError, match="must be one of"):
            PolicyDecision(decision='nope')  # type: ignore

    def test_empty_decision_rejected(self):
        with pytest.raises(ValidationError, match="must be one of"):
            PolicyDecision(decision='')  # type: ignore

    def test_similar_but_wrong_decision_rejected(self):
        """Case sensitivity matters — 'Allow' is not 'allow'."""
        with pytest.raises(ValidationError):
            PolicyDecision(decision='Allow')  # type: ignore

    def test_none_decision_rejected(self):
        with pytest.raises(ValidationError):
            PolicyDecision(decision=None)  # type: ignore


# ======================================================================
# make_default_context Validation
# ======================================================================

class TestMakeDefaultContextValidation:
    """Tests that make_default_context validates keys and clamps risk_score."""

    def test_defaults_are_populated(self):
        ctx = make_default_context()
        assert ctx['risk_score'] == 0.0
        assert ctx['delegation_depth'] == 0
        assert ctx['approval_state'] == {}
        assert ctx['action_counts'] == {}
        assert ctx['extra'] == {}
        assert 'timestamp' in ctx

    def test_valid_override_accepted(self):
        ctx = make_default_context(risk_score=75.0, delegation_depth=2)
        assert ctx['risk_score'] == 75.0
        assert ctx['delegation_depth'] == 2

    def test_unknown_key_rejected(self):
        with pytest.raises(ValidationError, match='Unknown GovernanceContext keys'):
            make_default_context(invalid_key=42)

    def test_multiple_unknown_keys_rejected(self):
        with pytest.raises(ValidationError, match='Unknown'):
            make_default_context(foo=1, bar=2)

    def test_risk_score_clamped_above_100(self):
        ctx = make_default_context(risk_score=150.0)
        assert ctx['risk_score'] == 100.0

    def test_risk_score_clamped_below_0(self):
        ctx = make_default_context(risk_score=-25.0)
        assert ctx['risk_score'] == 0.0

    def test_risk_score_at_boundary_100(self):
        ctx = make_default_context(risk_score=100.0)
        assert ctx['risk_score'] == 100.0

    def test_risk_score_at_boundary_0(self):
        ctx = make_default_context(risk_score=0.0)
        assert ctx['risk_score'] == 0.0

    def test_risk_score_normal_value_unchanged(self):
        ctx = make_default_context(risk_score=42.5)
        assert ctx['risk_score'] == 42.5


# ======================================================================
# Exception Hierarchy
# ======================================================================

class TestExceptionHierarchy:
    """Tests that the exception hierarchy is properly structured."""

    def test_validation_error_is_governance_error(self):
        assert issubclass(ValidationError, GovernanceError)

    def test_governance_error_is_exception(self):
        assert issubclass(GovernanceError, Exception)

    def test_validation_error_catchable_as_governance_error(self):
        with pytest.raises(GovernanceError):
            raise ValidationError("test")

    def test_validation_error_catchable_as_exception(self):
        with pytest.raises(Exception):
            raise ValidationError("test")

    def test_validation_error_message_preserved(self):
        try:
            raise ValidationError("specific message here")
        except ValidationError as e:
            assert "specific message here" in str(e)
