from __future__ import annotations

import datetime

import pytest

from agsl.engine import PolicyEngine
from agsl.rules import Rule
from shared.models import PolicyQuery, make_default_context


# ====================================================================== #
# MUT-ENGINE-024: Specificity Tie-Breaking Weights                       #
# ====================================================================== #

def test_kill_mut_engine_024_specificity_tie_breaker():
    """Verify tie-breaking between explicit principal + ANY resource vs EVERYONE + explicit resource.

    Rule 1 (RULE_AGENT_ANY):
      principal='DevAgent' (w_s = 2), resource='ANY' (w_r = 1) -> S(r) = 3
    Rule 2 (RULE_EVERYONE_PROD):
      principal='EVERYONE' (w_s = 1), resource='Prod' (w_r = 2) -> S(r) = 3

    In the standard engine: both have priority 2 (deny) and specificity 3.
    When query has resource='ANY', both rules match conservatively.
    Candidate evaluation evaluates RULE_AGENT_ANY first.
    Because RULE_EVERYONE_PROD ties with (2, 3) rather than strictly exceeding it,
    RULE_AGENT_ANY remains best, reporting ['RULE_AGENT_ANY'].

    Under MUT-ENGINE-024: w_r for explicit resource is mutated from 2 to 3.
    RULE_EVERYONE_PROD achieves S(r) = 1 + 3 = 4, which exceeds (2, 3) and mistakenly
    overtakes RULE_AGENT_ANY, reporting ['RULE_EVERYONE_PROD'].
    """
    rule_agent_any = Rule(
        id="RULE_AGENT_ANY",
        principal="DevAgent",
        verb="cannot",
        action="deploy",
        resource="ANY",
        effect="deny",
    )
    rule_everyone_prod = Rule(
        id="RULE_EVERYONE_PROD",
        principal="EVERYONE",
        verb="cannot",
        action="deploy",
        resource="Prod",
        effect="deny",
    )

    engine = PolicyEngine([rule_agent_any, rule_everyone_prod])
    query = PolicyQuery(
        agent_id="DevAgent",
        action="deploy",
        resource="ANY",
        context=make_default_context(),
    )
    decision = engine.check(query)

    assert decision.decision == "deny"
    assert decision.policy_ids == ["RULE_AGENT_ANY"]


# ====================================================================== #
# MUT-ENGINE-029: Early exit only at maximal specificity                 #
# ====================================================================== #

def test_kill_mut_engine_029_early_exit_waits_for_the_most_specific_deny():
    """The most specific deny is reported even when a less specific deny is examined first.

    Both rules deny, so the verdict is the same either way. Under MUT-ENGINE-029 the early
    exit fires for any deny that is not maximally specific, and the audit trail would name
    RULE_EVERYONE_PROD (S = 3) instead of RULE_AGENT_PROD (S = 4).
    """
    rule_everyone_prod = Rule(
        id="RULE_EVERYONE_PROD",
        principal="EVERYONE",
        verb="cannot",
        action="deploy",
        resource="Prod",
        effect="deny",
    )
    rule_agent_prod = Rule(
        id="RULE_AGENT_PROD",
        principal="DevAgent",
        verb="cannot",
        action="deploy",
        resource="Prod",
        effect="deny",
    )

    engine = PolicyEngine([rule_everyone_prod, rule_agent_prod])
    query = PolicyQuery(
        agent_id="DevAgent",
        action="deploy",
        resource="Prod",
        context=make_default_context(),
    )
    decision = engine.check(query)

    assert decision.decision == "deny"
    assert decision.policy_ids == ["RULE_AGENT_PROD"]


# ====================================================================== #
# MUT-ENGINE-005, 016, 033, 034: the early exit itself                   #
# ====================================================================== #

def test_kill_early_exit_mutants_a_decided_deny_survives_a_later_rule_that_fails():
    """Once the most specific deny matched, later rules are not evaluated.

    RULE_LATER cannot be evaluated here (a naive timestamp under strict_utc raises). Without
    the early exit the error turns the result into the fail-close deny, which is still a deny
    but names no rule, so the audit trail would lose RULE_FIRST.
    """
    rule_first = Rule(
        id="RULE_FIRST",
        principal="DevAgent",
        verb="cannot",
        action="deploy",
        resource="Prod",
        effect="deny",
    )
    rule_later = Rule(
        id="RULE_LATER",
        principal="EVERYONE",
        verb="cannot",
        action="deploy",
        resource="Prod",
        effect="deny",
        modifier={"temporal_mod": {"after": "17:00"}},
    )
    context = make_default_context()
    context["timestamp"] = datetime.datetime(2026, 6, 15, 18, 0)
    context["strict_utc"] = True
    query = PolicyQuery(agent_id="DevAgent", action="deploy", resource="Prod", context=context)

    failing = PolicyEngine([rule_later]).check(query)
    assert (failing.decision, failing.policy_ids) == ("deny", [])

    decision = PolicyEngine([rule_first, rule_later]).check(query)
    assert decision.decision == "deny"
    assert decision.policy_ids == ["RULE_FIRST"]
