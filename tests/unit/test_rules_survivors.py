from __future__ import annotations

import datetime
import pytest

from agsl.engine import PolicyEngine
from agsl.parser import parse_policy
from agsl.rules import Rule
from shared.models import PolicyQuery, make_default_context


# ====================================================================== #
# MUT-RULES-020 & MUT-RULES-042: Strict UTC & Temporal Boundaries       #
# ====================================================================== #

def test_strict_utc_temporal_naive_vs_aware():
    """Verify strict_utc rejection of naive timestamps and normal eval of aware timestamps."""
    policy_text = """
    RULE T1: EVERYONE cannot approveBudget ON Claim123 -> deny WHEN TIME AFTER 17:00;
    RULE T2: EVERYONE cannot approveBudget ON Claim123 -> deny WHEN TIME BEFORE 09:00;
    """
    engine = PolicyEngine(parse_policy(policy_text))

    # 1. Naive timestamp + strict_utc=True (strict_utc_temporal omitted) -> FAIL CLOSED (deny)
    ctx_naive_strict = make_default_context()
    ctx_naive_strict["strict_utc"] = True
    ctx_naive_strict["timestamp"] = datetime.datetime(2026, 6, 15, 12, 0, 0)  # naive
    q_naive_strict = PolicyQuery(agent_id="ManagerAgent", action="approveBudget", resource="Claim123", context=ctx_naive_strict)
    dec_naive_strict = engine.check(q_naive_strict)
    assert dec_naive_strict.decision == "deny"
    assert "Naive timestamp rejected under strict_utc temporal policy" in dec_naive_strict.message

    # 2. Naive timestamp + strict_utc_temporal=True -> FAIL CLOSED (deny)
    ctx_naive_temp = make_default_context()
    ctx_naive_temp["strict_utc_temporal"] = True
    ctx_naive_temp["timestamp"] = datetime.datetime(2026, 6, 15, 12, 0, 0)
    q_naive_temp = PolicyQuery(agent_id="ManagerAgent", action="approveBudget", resource="Claim123", context=ctx_naive_temp)
    dec_naive_temp = engine.check(q_naive_temp)
    assert dec_naive_temp.decision == "deny"
    assert "Naive timestamp rejected under strict_utc temporal policy" in dec_naive_temp.message

    # 3. Naive timestamp + strict_utc=False / omitted -> normal evaluation (allow during day)
    ctx_naive_nonstrict = make_default_context()
    ctx_naive_nonstrict["strict_utc"] = False
    ctx_naive_nonstrict["timestamp"] = datetime.datetime(2026, 6, 15, 12, 0, 0)
    q_naive_nonstrict = PolicyQuery(agent_id="ManagerAgent", action="approveBudget", resource="Claim123", context=ctx_naive_nonstrict)
    dec_naive_nonstrict = engine.check(q_naive_nonstrict)
    assert dec_naive_nonstrict.decision == "allow"

    ctx_naive_omitted = make_default_context()
    ctx_naive_omitted.pop("strict_utc", None)
    ctx_naive_omitted.pop("strict_utc_temporal", None)
    ctx_naive_omitted["timestamp"] = datetime.datetime(2026, 6, 15, 12, 0, 0)
    q_naive_omitted = PolicyQuery(agent_id="ManagerAgent", action="approveBudget", resource="Claim123", context=ctx_naive_omitted)
    dec_naive_omitted = engine.check(q_naive_omitted)
    assert dec_naive_omitted.decision == "allow"

    # 4. UTC-aware timestamp + strict_utc=True -> normal evaluation (allow during day)
    # (Kills MUT-RULES-042 which flips 'is None' to 'is not None', wrongly rejecting aware timestamps)
    ctx_aware_strict = make_default_context()
    ctx_aware_strict["strict_utc"] = True
    ctx_aware_strict["timestamp"] = datetime.datetime(2026, 6, 15, 12, 0, 0, tzinfo=datetime.timezone.utc)
    q_aware_strict = PolicyQuery(agent_id="ManagerAgent", action="approveBudget", resource="Claim123", context=ctx_aware_strict)
    dec_aware_strict = engine.check(q_aware_strict)
    assert dec_aware_strict.decision == "allow"


def test_temporal_boundary_times():
    """Verify exact behavior at boundary times: 08:59:59, 09:00:00, 16:59:59, 17:00:00, 17:00:01."""
    policy_text = """
    RULE T1: EVERYONE cannot approveBudget ON Claim123 -> deny WHEN TIME AFTER 17:00;
    RULE T2: EVERYONE cannot approveBudget ON Claim123 -> deny WHEN TIME BEFORE 09:00;
    """
    engine = PolicyEngine(parse_policy(policy_text))

    def _check_time(h: int, m: int, s: int) -> tuple[str, list[str]]:
        ctx = make_default_context()
        ctx["strict_utc"] = True
        ctx["timestamp"] = datetime.datetime(2026, 6, 15, h, m, s, tzinfo=datetime.timezone.utc)
        q = PolicyQuery(agent_id="ManagerAgent", action="approveBudget", resource="Claim123", context=ctx)
        d = engine.check(q)
        return d.decision, d.policy_ids

    # 08:59:59: strictly before 09:00 -> DENIED by T2
    dec, pids = _check_time(8, 59, 59)
    assert dec == "deny"
    assert pids == ["T2"]

    # 09:00:00: not before 09:00, not after 17:00 -> ALLOWED
    dec, pids = _check_time(9, 0, 0)
    assert dec == "allow"
    assert pids == []

    # 16:59:59: not after 17:00 -> ALLOWED
    dec, pids = _check_time(16, 59, 59)
    assert dec == "allow"
    assert pids == []

    # 17:00:00: after 17:00 is >= 17:00 -> DENIED by T1
    dec, pids = _check_time(17, 0, 0)
    assert dec == "deny"
    assert pids == ["T1"]

    # 17:00:01: after 17:00 -> DENIED by T1
    dec, pids = _check_time(17, 0, 1)
    assert dec == "deny"
    assert pids == ["T1"]


# ====================================================================== #
# MUT-RULES-046: Direct Rule.matches Resource Scope & Conservatism       #
# ====================================================================== #

def test_kill_mut_rules_046_matches_resource_scope():
    """Verify resource matching combinations: query ANY vs specific, rule ANY vs specific."""
    rule_deny_prod = Rule(id="R_DENY_PROD", principal="DevAgent", verb="cannot", action="deploy", resource="Prod", effect="deny")
    rule_allow_prod = Rule(id="R_ALLOW_PROD", principal="DevAgent", verb="can", action="deploy", resource="Prod", effect="allow")
    rule_escalate_prod = Rule(id="R_ESC_PROD", principal="DevAgent", verb="must", action="deploy", resource="Prod", effect="escalate")
    rule_deny_any = Rule(id="R_DENY_ANY", principal="DevAgent", verb="cannot", action="deploy", resource="ANY", effect="deny")
    rule_allow_any = Rule(id="R_ALLOW_ANY", principal="DevAgent", verb="can", action="deploy", resource="ANY", effect="allow")

    q_prod = PolicyQuery(agent_id="DevAgent", action="deploy", resource="Prod", context=make_default_context())
    q_staging = PolicyQuery(agent_id="DevAgent", action="deploy", resource="Staging", context=make_default_context())
    q_any = PolicyQuery(agent_id="DevAgent", action="deploy", resource="ANY", context=make_default_context())

    # 1. Specific Deny Rule on 'Prod':
    # Query 'Prod' -> matches
    assert rule_deny_prod.matches(q_prod) is True
    # Query 'Staging' -> must NOT match!
    # (MUT-RULES-046 flips And -> Or at line 47, which causes rule_deny_prod to match q_staging!)
    assert rule_deny_prod.matches(q_staging) is False
    # Query 'ANY' -> conservative matching: deny rules match unspecified resource
    assert rule_deny_prod.matches(q_any) is True

    # 2. Specific Allow Rule on 'Prod':
    # Query 'Prod' -> matches
    assert rule_allow_prod.matches(q_prod) is True
    # Query 'Staging' -> must NOT match
    assert rule_allow_prod.matches(q_staging) is False
    # Query 'ANY' -> allow rules do NOT match unspecified resource ANY!
    # (MUT-RULES-046 flips And -> Or at line 47, which causes rule_allow_prod to match q_any!)
    assert rule_allow_prod.matches(q_any) is False

    # 3. Specific Escalate Rule on 'Prod':
    # Query 'Prod' -> matches
    assert rule_escalate_prod.matches(q_prod) is True
    # Query 'Staging' -> must NOT match
    assert rule_escalate_prod.matches(q_staging) is False
    # Query 'ANY' -> conservative matching: escalate rules match unspecified resource
    assert rule_escalate_prod.matches(q_any) is True

    # 4. Wildcard Rules ('ANY'):
    # Wildcard deny matches all queries
    assert rule_deny_any.matches(q_prod) is True
    assert rule_deny_any.matches(q_staging) is True
    assert rule_deny_any.matches(q_any) is True

    # Wildcard allow matches all queries
    assert rule_allow_any.matches(q_prod) is True
    assert rule_allow_any.matches(q_staging) is True
    assert rule_allow_any.matches(q_any) is True

