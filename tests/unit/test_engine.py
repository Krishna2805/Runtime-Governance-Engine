"""Unit tests for agsl.engine.PolicyEngine."""

import datetime


from agsl.engine import PolicyEngine
from agsl.rules import Rule
from shared.models import GovernanceContext, PolicyQuery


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
#  Default behaviour                                                     #
# ====================================================================== #

class TestDefaultBehaviour:
    def test_no_rules_returns_default_allow(self):
        engine = PolicyEngine([])
        dec = engine.check(_query())
        assert dec.decision == 'allow'
        assert dec.policy_ids == []

    def test_no_matching_rule_returns_default_allow(self):
        rule = _rule(action='delete')  # won't match a 'deploy' query
        engine = PolicyEngine([rule])
        dec = engine.check(_query(action='deploy'))
        assert dec.decision == 'allow'


# ====================================================================== #
#  Single-rule matching                                                  #
# ====================================================================== #

class TestSingleRule:
    def test_allow_rule(self):
        engine = PolicyEngine([_rule(effect='allow')])
        dec = engine.check(_query())
        assert dec.decision == 'allow'
        assert dec.policy_ids == ['R1']

    def test_deny_rule(self):
        engine = PolicyEngine([_rule(effect='deny')])
        dec = engine.check(_query())
        assert dec.decision == 'deny'

    def test_escalate_rule(self):
        engine = PolicyEngine([_rule(effect='escalate')])
        dec = engine.check(_query())
        assert dec.decision == 'escalate'


# ====================================================================== #
#  Priority: deny > escalate > allow                                     #
# ====================================================================== #

class TestPriority:
    def test_deny_beats_allow(self):
        rules = [
            _rule(id='R-allow', effect='allow', principal='EVERYONE'),
            _rule(id='R-deny', effect='deny', principal='EVERYONE'),
        ]
        engine = PolicyEngine(rules)
        dec = engine.check(_query())
        assert dec.decision == 'deny'
        assert dec.policy_ids == ['R-deny']

    def test_deny_beats_escalate(self):
        rules = [
            _rule(id='R-esc', effect='escalate', principal='EVERYONE'),
            _rule(id='R-deny', effect='deny', principal='EVERYONE'),
        ]
        engine = PolicyEngine(rules)
        dec = engine.check(_query())
        assert dec.decision == 'deny'

    def test_escalate_beats_allow(self):
        rules = [
            _rule(id='R-allow', effect='allow', principal='EVERYONE'),
            _rule(id='R-esc', effect='escalate', principal='EVERYONE'),
        ]
        engine = PolicyEngine(rules)
        dec = engine.check(_query())
        assert dec.decision == 'escalate'

    def test_all_three_effects_deny_wins(self):
        rules = [
            _rule(id='R-allow', effect='allow', principal='EVERYONE'),
            _rule(id='R-esc', effect='escalate', principal='EVERYONE'),
            _rule(id='R-deny', effect='deny', principal='EVERYONE'),
        ]
        engine = PolicyEngine(rules)
        dec = engine.check(_query())
        assert dec.decision == 'deny'


# ====================================================================== #
#  Wildcard resource 'ANY'                                               #
# ====================================================================== #

class TestWildcardResource:
    def test_any_resource_matches_specific_query(self):
        rule = _rule(resource='ANY')
        engine = PolicyEngine([rule])
        dec = engine.check(_query(resource='prod'))
        assert dec.decision == 'allow'
        assert dec.policy_ids == ['R1']

    def test_any_resource_deny_beats_exact_allow(self):
        """A deny rule on ANY should outrank an allow on 'prod'."""
        rules = [
            _rule(id='R-allow', resource='prod', effect='allow'),
            _rule(id='R-deny', resource='ANY', effect='deny'),
        ]
        engine = PolicyEngine(rules)
        dec = engine.check(_query(resource='prod'))
        assert dec.decision == 'deny'


# ====================================================================== #
#  Wildcard principal 'EVERYONE'                                         #
# ====================================================================== #

class TestWildcardPrincipal:
    def test_everyone_matches_any_agent(self):
        rule = _rule(principal='EVERYONE')
        engine = PolicyEngine([rule])
        dec = engine.check(_query(agent_id='random-agent'))
        assert dec.decision == 'allow'


# ====================================================================== #
#  Fail-close on exception                                               #
# ====================================================================== #

class TestFailClose:
    def test_exception_during_evaluation_returns_deny(self):
        """When a rule raises during matches(), the engine must fail-close."""

        class BrokenRule(Rule):
            def matches(self, query):
                raise RuntimeError("boom")

        broken = BrokenRule(
            id='R-broken',
            principal='agent-1',
            verb='can',
            action='deploy',
            resource='prod',
            effect='allow',
        )
        engine = PolicyEngine([broken])
        dec = engine.check(_query())
        assert dec.decision == 'deny'
        assert 'boom' in dec.message

    def test_exception_during_decision_returns_deny(self):
        """When a rule raises during decision(), the engine must fail-close."""

        class BadDecisionRule(Rule):
            def matches(self, query):
                return True

            def decision(self, query):
                raise ValueError("bad decision")

        bad = BadDecisionRule(
            id='R-bad',
            principal='agent-1',
            verb='can',
            action='deploy',
            resource='prod',
            effect='allow',
        )
        engine = PolicyEngine([bad])
        dec = engine.check(_query())
        assert dec.decision == 'deny'
        assert 'bad decision' in dec.message


# ====================================================================== #
#  reload()                                                              #
# ====================================================================== #

class TestReload:
    def test_reload_replaces_rules(self):
        engine = PolicyEngine([_rule(effect='allow')])
        dec = engine.check(_query())
        assert dec.decision == 'allow'

        engine.reload([_rule(effect='deny')])
        dec = engine.check(_query())
        assert dec.decision == 'deny'

    def test_reload_to_empty_gives_default_allow(self):
        engine = PolicyEngine([_rule(effect='deny')])
        engine.reload([])
        dec = engine.check(_query())
        assert dec.decision == 'allow'


# ====================================================================== #
#  Index correctness                                                     #
# ====================================================================== #

class TestIndexing:
    def test_rules_for_different_actions_dont_interfere(self):
        rules = [
            _rule(id='R-deploy', action='deploy', effect='deny'),
            _rule(id='R-read', action='read', resource='prod', effect='allow'),
        ]
        engine = PolicyEngine(rules)

        deploy_dec = engine.check(_query(action='deploy'))
        assert deploy_dec.decision == 'deny'

        read_dec = engine.check(_query(action='read'))
        assert read_dec.decision == 'allow'

    def test_multiple_rules_same_key(self):
        rules = [
            _rule(id='R1', effect='allow'),
            _rule(id='R2', effect='escalate'),
        ]
        engine = PolicyEngine(rules)
        dec = engine.check(_query())
        assert dec.decision == 'escalate'


# ====================================================================== #
#  Modifier-driven matching via engine                                   #
# ====================================================================== #

class TestModifiersThroughEngine:
    def test_approval_modifier_blocks_when_not_approved(self):
        rule = _rule(
            effect='allow',
            modifier={'approval_mod': {'approver': 'boss'}},
        )
        engine = PolicyEngine([rule])
        dec = engine.check(_query(approval_state={'boss': False}))
        # Rule doesn't match → default allow (but with empty policy_ids)
        assert dec.decision == 'allow'
        assert dec.policy_ids == []

    def test_temporal_modifier_within_window(self):
        rule = _rule(
            effect='deny',
            modifier={'temporal_mod': {'after': '22:00'}},
        )
        engine = PolicyEngine([rule])
        # 23:00 is after 22:00 → rule matches → deny
        dec = engine.check(_query(
            timestamp=datetime.datetime(2026, 1, 15, 23, 0, 0),
        ))
        assert dec.decision == 'deny'

    def test_temporal_modifier_outside_window(self):
        rule = _rule(
            effect='deny',
            modifier={'temporal_mod': {'after': '22:00'}},
        )
        engine = PolicyEngine([rule])
        # 10:00 is before 22:00 → rule doesn't match → default allow
        dec = engine.check(_query(
            timestamp=datetime.datetime(2026, 1, 15, 10, 0, 0),
        ))
        assert dec.decision == 'allow'
        assert dec.policy_ids == []

    def test_threshold_modifier_triggers_escalation(self):
        rule = _rule(
            effect='escalate',
            modifier={'threshold_mod': {'action': 'deploy', 'limit': 5}},
        )
        engine = PolicyEngine([rule])
        dec = engine.check(_query(action_counts={'deploy': 7}))
        assert dec.decision == 'escalate'


# ====================================================================== #
#  Edge cases                                                            #
# ====================================================================== #

class TestEdgeCases:
    def test_query_resource_is_any_literal(self):
        """A query whose resource is literally 'ANY' is treated as unspecified:
        for deny/escalate rules it conservatively matches all rules for that action."""
        rule_specific = _rule(id='R-specific', resource='prod', effect='deny')
        rule_any = _rule(id='R-any', resource='ANY', effect='allow')
        engine = PolicyEngine([rule_specific, rule_any])
        dec = engine.check(_query(resource='ANY'))
        # Conservative matching: R-specific (deny) matches and takes priority over R-any (allow)
        assert dec.decision == 'deny'
        assert dec.policy_ids == ['R-specific']

    def test_principal_case_sensitive(self):
        rule = _rule(principal='Agent-1')
        engine = PolicyEngine([rule])
        dec = engine.check(_query(agent_id='agent-1'))
        # Should NOT match — principals are case-sensitive
        assert dec.policy_ids == []


# ====================================================================== #
#  Structural Specificity (Equations 2 & 3)                              #
# ====================================================================== #

class TestStructuralSpecificity:
    def test_explicit_agent_beats_everyone_on_equal_priority(self):
        """When two rules have the same effect/priority, explicit agent (ws=2)
        beats wildcard EVERYONE (ws=1)."""
        rule_wildcard = _rule(id='R-wildcard', principal='EVERYONE', effect='allow', resource='prod')
        rule_explicit = _rule(id='R-explicit', principal='DevAgent', effect='allow', resource='prod')
        # Even if wildcard is listed first, explicit agent must win by specificity
        engine = PolicyEngine([rule_wildcard, rule_explicit])
        dec = engine.check(_query(agent_id='DevAgent', resource='prod'))
        assert dec.policy_ids == ['R-explicit']

    def test_explicit_resource_beats_any_on_equal_priority(self):
        """When two rules have the same effect/priority, explicit resource (wr=2)
        beats wildcard ANY (wr=1)."""
        rule_any = _rule(id='R-any', principal='DevAgent', effect='escalate', resource='ANY')
        rule_prod = _rule(id='R-prod', principal='DevAgent', effect='escalate', resource='prod')
        engine = PolicyEngine([rule_any, rule_prod])
        dec = engine.check(_query(agent_id='DevAgent', resource='prod'))
        assert dec.policy_ids == ['R-prod']

    def test_specificity_weights_exact_tie_breaker(self):
        rule_everyone_prod = _rule(id='R-ev-prod', principal='EVERYONE', effect='allow', resource='prod')
        rule_agent_any = _rule(id='R-ag-any', principal='DevAgent', effect='allow', resource='ANY')
        engine = PolicyEngine([rule_everyone_prod, rule_agent_any])
        dec = engine.check(_query(agent_id='DevAgent', resource='prod'))
        assert dec.decision == 'allow'

    def test_priority_allow_vs_escalate_ordering(self):
        rule_allow = _rule(id='R-allow', principal='DevAgent', effect='allow', resource='prod')
        rule_esc = _rule(id='R-esc', principal='DevAgent', effect='escalate', resource='prod')
        engine = PolicyEngine([rule_allow, rule_esc])
        dec = engine.check(_query(agent_id='DevAgent', resource='prod'))
        assert dec.decision == 'escalate'
        assert dec.policy_ids == ['R-esc']

    def test_query_any_does_not_match_specific_allow_rule_under_default_deny(self):
        rule = _rule(id='R-allow-prod', principal='DevAgent', effect='allow', resource='prod')
        engine = PolicyEngine([rule], default_decision='deny')
        dec = engine.check(_query(agent_id='DevAgent', resource='ANY'))
        assert dec.decision == 'deny'
        assert dec.policy_ids == []

    def test_governs_under_default_deny(self):
        engine = PolicyEngine([], default_decision='deny')
        assert engine.governs('UnknownAgent', 'unknownAction') is True


