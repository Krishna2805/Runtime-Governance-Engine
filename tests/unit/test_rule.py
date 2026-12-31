"""Unit tests for agsl.rules.Rule — matches() and decision()."""

import datetime
import pytest

from agsl.rules import Rule
from shared.models import GovernanceContext, PolicyDecision, PolicyQuery


# ====================================================================== #
#  Helpers                                                               #
# ====================================================================== #

def _ctx(
    *,
    timestamp: datetime.datetime | None = None,
    risk_score: float = 0.0,
    approval_state: dict[str, bool] | None = None,
    delegation_depth: int = 0,
    action_counts: dict[str, int] | None = None,
    extra: dict | None = None,
) -> GovernanceContext:
    """Convenience builder for GovernanceContext."""
    return GovernanceContext(
        timestamp=timestamp or datetime.datetime(2026, 1, 15, 12, 0, 0),
        risk_score=risk_score,
        approval_state=approval_state or {},
        delegation_depth=delegation_depth,
        action_counts=action_counts or {},
        extra=extra or {},
    )


def _query(
    agent_id: str = 'agent-1',
    action: str = 'deploy',
    resource: str = 'prod',
    **ctx_kwargs,
) -> PolicyQuery:
    return PolicyQuery(
        agent_id=agent_id,
        action=action,
        resource=resource,
        context=_ctx(**ctx_kwargs),
    )


def _rule(
    *,
    id: str = 'R1',
    principal: str = 'agent-1',
    verb: str = 'can',
    action: str = 'deploy',
    resource: str = 'prod',
    effect: str = 'allow',
    modifier: dict | None = None,
) -> Rule:
    return Rule(
        id=id,
        principal=principal,
        verb=verb,
        action=action,
        resource=resource,
        effect=effect,
        modifier=modifier,
    )


# ====================================================================== #
#  Principal matching                                                    #
# ====================================================================== #

class TestPrincipalMatching:
    def test_exact_principal_match(self):
        rule = _rule(principal='agent-1')
        assert rule.matches(_query(agent_id='agent-1'))

    def test_exact_principal_mismatch(self):
        rule = _rule(principal='agent-1')
        assert not rule.matches(_query(agent_id='agent-2'))

    def test_everyone_wildcard(self):
        rule = _rule(principal='EVERYONE')
        assert rule.matches(_query(agent_id='any-agent'))

    def test_everyone_wildcard_different_agents(self):
        rule = _rule(principal='EVERYONE')
        assert rule.matches(_query(agent_id='agent-X'))
        assert rule.matches(_query(agent_id='agent-Y'))


# ====================================================================== #
#  Action matching                                                       #
# ====================================================================== #

class TestActionMatching:
    def test_exact_action_match(self):
        rule = _rule(action='deploy')
        assert rule.matches(_query(action='deploy'))

    def test_action_mismatch(self):
        rule = _rule(action='deploy')
        assert not rule.matches(_query(action='delete'))


# ====================================================================== #
#  Resource matching                                                     #
# ====================================================================== #

class TestResourceMatching:
    def test_exact_resource_match(self):
        rule = _rule(resource='prod')
        assert rule.matches(_query(resource='prod'))

    def test_resource_mismatch(self):
        rule = _rule(resource='prod')
        assert not rule.matches(_query(resource='staging'))

    def test_any_wildcard_resource(self):
        rule = _rule(resource='ANY')
        assert rule.matches(_query(resource='prod'))
        assert rule.matches(_query(resource='staging'))
        assert rule.matches(_query(resource='whatever'))


# ====================================================================== #
#  Approval modifier                                                     #
# ====================================================================== #

class TestApprovalModifier:
    def test_approved(self):
        rule = _rule(modifier={'approval_mod': {'approver': 'alice'}})
        q = _query(approval_state={'alice': True})
        assert rule.matches(q)

    def test_not_approved(self):
        rule = _rule(modifier={'approval_mod': {'approver': 'alice'}})
        q = _query(approval_state={'alice': False})
        assert not rule.matches(q)

    def test_approver_missing(self):
        rule = _rule(modifier={'approval_mod': {'approver': 'alice'}})
        q = _query(approval_state={})
        assert not rule.matches(q)

    def test_approval_state_empty_context(self):
        rule = _rule(modifier={'approval_mod': {'approver': 'alice'}})
        q = _query()
        assert not rule.matches(q)

    def test_negative_approval_matches_when_not_approved(self):
        rule = _rule(modifier={'approval_mod': {'approver': 'SRELeadAgent', 'negative': True}})
        q = _query(approval_state={'SRELeadAgent': False})
        assert rule.matches(q)

    def test_negative_approval_matches_when_empty_state(self):
        rule = _rule(modifier={'approval_mod': {'approver': 'SRELeadAgent', 'negative': True}})
        q = _query(approval_state={})
        assert rule.matches(q)

    def test_negative_approval_fails_when_approved(self):
        rule = _rule(modifier={'approval_mod': {'approver': 'SRELeadAgent', 'negative': True}})
        q = _query(approval_state={'SRELeadAgent': True})
        assert not rule.matches(q)

    def test_deny_effect_with_negative_approval(self):
        rule = _rule(
            effect='deny',
            modifier={'approval_mod': {'approver': 'ReleaseManager', 'negative': True}},
        )
        assert rule.effect == 'deny'
        # Unapproved -> rule matches
        q_unapproved = _query(approval_state={'ReleaseManager': False})
        assert rule.matches(q_unapproved)
        # Approved -> rule does not match
        q_approved = _query(approval_state={'ReleaseManager': True})
        assert not rule.matches(q_approved)

    def test_threshold_combined_with_negative_approval(self):
        rule = _rule(
            effect='escalate',
            modifier={
                'threshold_mod': {'action': 'restart_pod', 'limit': 2},
                'approval_mod': {'approver': 'SRELeadAgent', 'negative': True},
            },
        )
        # Quadrant 1: count >= 2 AND unapproved -> matches
        q1 = _query(action_counts={'restart_pod': 2}, approval_state={'SRELeadAgent': False})
        assert rule.matches(q1)

        # Quadrant 2: count >= 2 AND approved -> does not match
        q2 = _query(action_counts={'restart_pod': 2}, approval_state={'SRELeadAgent': True})
        assert not rule.matches(q2)

        # Quadrant 3: count < 2 AND unapproved -> does not match
        q3 = _query(action_counts={'restart_pod': 1}, approval_state={'SRELeadAgent': False})
        assert not rule.matches(q3)

        # Quadrant 4: count < 2 AND approved -> does not match
        q4 = _query(action_counts={'restart_pod': 1}, approval_state={'SRELeadAgent': True})
        assert not rule.matches(q4)




# ====================================================================== #
#  Threshold modifier                                                    #
# ====================================================================== #

class TestThresholdModifier:
    def test_at_limit(self):
        rule = _rule(modifier={'threshold_mod': {'action': 'deploy', 'limit': 5}})
        q = _query(action_counts={'deploy': 5})
        assert rule.matches(q)

    def test_above_limit(self):
        rule = _rule(modifier={'threshold_mod': {'action': 'deploy', 'limit': 5}})
        q = _query(action_counts={'deploy': 10})
        assert rule.matches(q)

    def test_below_limit(self):
        rule = _rule(modifier={'threshold_mod': {'action': 'deploy', 'limit': 5}})
        q = _query(action_counts={'deploy': 3})
        assert not rule.matches(q)

    def test_action_missing_from_counts(self):
        rule = _rule(modifier={'threshold_mod': {'action': 'deploy', 'limit': 1}})
        q = _query(action_counts={})
        assert not rule.matches(q)


# ====================================================================== #
#  Temporal modifier                                                     #
# ====================================================================== #

class TestTemporalModifier:
    def test_after_bound_pass(self):
        rule = _rule(modifier={'temporal_mod': {'after': '09:00'}})
        q = _query(timestamp=datetime.datetime(2026, 1, 15, 10, 0, 0))
        assert rule.matches(q)

    def test_after_bound_fail(self):
        rule = _rule(modifier={'temporal_mod': {'after': '09:00'}})
        q = _query(timestamp=datetime.datetime(2026, 1, 15, 8, 0, 0))
        assert not rule.matches(q)

    def test_after_bound_exact(self):
        """Timestamp exactly at 'after' should pass (>=)."""
        rule = _rule(modifier={'temporal_mod': {'after': '09:00'}})
        q = _query(timestamp=datetime.datetime(2026, 1, 15, 9, 0, 0))
        assert rule.matches(q)

    def test_before_bound_pass(self):
        rule = _rule(modifier={'temporal_mod': {'before': '17:00'}})
        q = _query(timestamp=datetime.datetime(2026, 1, 15, 12, 0, 0))
        assert rule.matches(q)

    def test_before_bound_fail(self):
        rule = _rule(modifier={'temporal_mod': {'before': '17:00'}})
        q = _query(timestamp=datetime.datetime(2026, 1, 15, 18, 0, 0))
        assert not rule.matches(q)

    def test_before_bound_exact(self):
        """Timestamp exactly at 'before' should fail (<)."""
        rule = _rule(modifier={'temporal_mod': {'before': '17:00'}})
        q = _query(timestamp=datetime.datetime(2026, 1, 15, 17, 0, 0))
        assert not rule.matches(q)

    def test_window_inside(self):
        rule = _rule(modifier={'temporal_mod': {'after': '09:00', 'before': '17:00'}})
        q = _query(timestamp=datetime.datetime(2026, 1, 15, 12, 0, 0))
        assert rule.matches(q)

    def test_window_outside_early(self):
        rule = _rule(modifier={'temporal_mod': {'after': '09:00', 'before': '17:00'}})
        q = _query(timestamp=datetime.datetime(2026, 1, 15, 7, 0, 0))
        assert not rule.matches(q)

    def test_window_outside_late(self):
        rule = _rule(modifier={'temporal_mod': {'after': '09:00', 'before': '17:00'}})
        q = _query(timestamp=datetime.datetime(2026, 1, 15, 20, 0, 0))
        assert not rule.matches(q)


# ====================================================================== #
#  Combined modifiers                                                    #
# ====================================================================== #

class TestCombinedModifiers:
    def test_all_modifiers_pass(self):
        rule = _rule(modifier={
            'approval_mod': {'approver': 'alice'},
            'threshold_mod': {'action': 'deploy', 'limit': 3},
            'temporal_mod': {'after': '08:00', 'before': '20:00'},
        })
        q = _query(
            approval_state={'alice': True},
            action_counts={'deploy': 5},
            timestamp=datetime.datetime(2026, 1, 15, 12, 0, 0),
        )
        assert rule.matches(q)

    def test_one_modifier_fails(self):
        """If approval passes but threshold fails, the rule should not match."""
        rule = _rule(modifier={
            'approval_mod': {'approver': 'alice'},
            'threshold_mod': {'action': 'deploy', 'limit': 10},
        })
        q = _query(
            approval_state={'alice': True},
            action_counts={'deploy': 2},
        )
        assert not rule.matches(q)


# ====================================================================== #
#  Rule without modifier                                                 #
# ====================================================================== #

class TestNoModifier:
    def test_no_modifier_matches(self):
        rule = _rule(modifier=None)
        assert rule.matches(_query())


# ====================================================================== #
#  decision()                                                            #
# ====================================================================== #

class TestDecision:
    @pytest.mark.parametrize('effect', ['allow', 'deny', 'escalate'])
    def test_decision_returns_correct_effect(self, effect):
        rule = _rule(id='R42', effect=effect)
        q = _query()
        dec = rule.decision(q)
        assert isinstance(dec, PolicyDecision)
        assert dec.decision == effect
        assert dec.policy_ids == ['R42']

    def test_decision_message_contains_action_and_resource(self):
        rule = _rule(id='R7', effect='deny')
        q = _query(action='deploy', resource='prod')
        dec = rule.decision(q)
        assert 'deploy' in dec.message
        assert 'prod' in dec.message
        assert 'R7' in dec.message


# ====================================================================== #
#  Step 1.4: Midnight-crossing temporal intervals                        #
# ====================================================================== #

class TestMidnightCrossingTemporal:
    """Temporal window AFTER 22:00 BEFORE 06:00 should use disjunction."""

    def test_midnight_crossing_inside_late_night(self):
        """23:00 is inside a 22:00-06:00 window."""
        rule = _rule(modifier={'temporal_mod': {'after': '22:00', 'before': '06:00'}})
        q = _query(timestamp=datetime.datetime(2026, 1, 15, 23, 0, 0))
        assert rule.matches(q)

    def test_midnight_crossing_inside_early_morning(self):
        """03:00 is inside a 22:00-06:00 window."""
        rule = _rule(modifier={'temporal_mod': {'after': '22:00', 'before': '06:00'}})
        q = _query(timestamp=datetime.datetime(2026, 1, 15, 3, 0, 0))
        assert rule.matches(q)

    def test_midnight_crossing_outside_midday(self):
        """12:00 is outside a 22:00-06:00 window."""
        rule = _rule(modifier={'temporal_mod': {'after': '22:00', 'before': '06:00'}})
        q = _query(timestamp=datetime.datetime(2026, 1, 15, 12, 0, 0))
        assert not rule.matches(q)

    def test_midnight_crossing_outside_afternoon(self):
        """15:00 is outside a 22:00-06:00 window."""
        rule = _rule(modifier={'temporal_mod': {'after': '22:00', 'before': '06:00'}})
        q = _query(timestamp=datetime.datetime(2026, 1, 15, 15, 0, 0))
        assert not rule.matches(q)

    def test_midnight_crossing_at_after_boundary(self):
        """22:00 exactly is inside (>=)."""
        rule = _rule(modifier={'temporal_mod': {'after': '22:00', 'before': '06:00'}})
        q = _query(timestamp=datetime.datetime(2026, 1, 15, 22, 0, 0))
        assert rule.matches(q)

    def test_midnight_crossing_at_before_boundary(self):
        """06:00 exactly is outside (<)."""
        rule = _rule(modifier={'temporal_mod': {'after': '22:00', 'before': '06:00'}})
        q = _query(timestamp=datetime.datetime(2026, 1, 15, 6, 0, 0))
        assert not rule.matches(q)

    def test_normal_window_still_works(self):
        """09:00-17:00 normal window should still work correctly."""
        rule = _rule(modifier={'temporal_mod': {'after': '09:00', 'before': '17:00'}})
        q_inside = _query(timestamp=datetime.datetime(2026, 1, 15, 12, 0, 0))
        q_outside = _query(timestamp=datetime.datetime(2026, 1, 15, 20, 0, 0))
        assert rule.matches(q_inside)
        assert not rule.matches(q_outside)

