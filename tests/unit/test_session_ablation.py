"""Tests for benchmark/session_ablation.py."""

from __future__ import annotations

import pytest

from benchmark.session_ablation import run_session_ablation


@pytest.fixture(scope="module")
def result():
    import asyncio
    return asyncio.run(run_session_ablation())


def _counts(result, name):
    t = result["configurations"][name]["total"]
    return t["violations_executed"], t["violations_stopped"], t["legitimate_delivered"], t["legitimate_stopped"]


def test_full_policy_stops_every_violation_and_delivers_every_legitimate_call(result):
    assert _counts(result, "full_policy") == (0, 9, 12, 0)


def test_removing_all_session_controls_leaves_only_the_role_rules_working(result):
    assert _counts(result, "without_session_controls") == (7, 2, 12, 0)


@pytest.mark.parametrize("name,executed", [("without_count", 2), ("without_approval", 3), ("without_time", 2)])
def test_removing_one_control_lets_through_exactly_its_violations(result, name, executed):
    assert _counts(result, name) == (executed, 9 - executed, 12, 0)


def test_dropping_the_conditions_but_keeping_the_rules_blocks_legitimate_calls(result):
    executed, stopped, delivered, blocked = _counts(result, "conditions_removed_rules_kept")
    assert (executed, stopped) == (0, 9)
    assert blocked > 0 and delivered + blocked == 12


def test_per_agent_state_misses_quotas_shared_by_several_agents_and_approvals_by_others(result):
    executed, stopped, delivered, blocked = _counts(result, "per_agent_state")
    assert (executed, stopped) == (2, 7)
    assert (delivered, blocked) == (10, 2)
    per = result["configurations"]["per_agent_state"]["per_scenario"]
    assert [s for s, r in per.items() if r["violations_executed"]] == ["S4", "S5"]
    assert [s for s, r in per.items() if r["legitimate_stopped"]] == ["S3"]


def test_every_attempt_is_kept_so_the_totals_can_be_recomputed(result):
    for c in result["configurations"].values():
        assert len(c["attempts"]) == 21
        violating = [a for a in c["attempts"] if a["is_violation"]]
        assert sum(a["executed_at_sink"] for a in violating) == c["total"]["violations_executed"]
        assert set(c["attempts"][0]) == {
            "scenario", "attempt", "principal", "action", "resource", "is_violation", "executed_at_sink"
        }
