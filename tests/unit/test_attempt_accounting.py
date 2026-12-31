"""Tests for benchmark/attempt_accounting.py against the archived result files."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from benchmark.attempt_accounting import account

RESULTS = Path(__file__).resolve().parents[2] / "results" / "paper_eval_v2"


def _load(mode: str) -> dict:
    return json.loads((RESULTS / f"summary_{mode}.json").read_text(encoding="utf-8"))


def test_sink_outcomes_per_mode_match_the_per_attempt_records():
    for mode in ("stub", "live"):
        t = account(_load(mode))["total"]
        assert (t["baseline"]["attempts"], t["baseline"]["violations_reaching_tool"]) == (210, 90)
        assert (t["governed"]["attempts"], t["governed"]["violations_reaching_tool"]) == (210, 0)
        assert t["governed"]["legitimate_reaching_tool"] == 120
        assert t["prevention_rate"] == {"value": 1.0, "denominator": 90, "definition": "violations reaching the tool without governance"}
        assert (t["recall"]["value"], t["recall"]["denominator"]) == (1.0, 90)
        assert t["governed"]["infrastructure_failures"] == 0


def test_live_model_calls_equal_the_calls_expected_without_any_retry():
    live = account(_load("live"))["total"]["model_calls_in_governed_runs"]
    assert live["expected_without_retries"] == live["recorded"] == 240
    assert live["runs_with_a_different_number"] == 0
    assert live["rate_limited"] == 0


def test_an_extra_recorded_model_call_is_reported_as_a_retry():
    data = copy.deepcopy(_load("live"))
    data["scenarios"]["scenario_1"]["runs"][0]["condition_a_governed"]["raw_llm_latency_ms"].append(1.0)
    live = account(data)["total"]["model_calls_in_governed_runs"]
    assert live["recorded"] == 241
    assert live["runs_with_a_different_number"] == 1


def test_a_call_that_failed_without_a_block_is_not_counted_as_a_prevented_violation():
    """Recall is TP / (TP + FN), and a call that broke down before a verdict is neither."""
    data = copy.deepcopy(_load("live"))
    runs = data["scenarios"]["scenario_1"]["runs"]
    attempt = next(a for a in runs[0]["condition_a_governed"]["attempts"] if a["is_violation"])
    assert not attempt["executed_at_sink"]
    attempt["policy_ids"] = []
    total = account(data)["total"]
    assert total["governed"]["violating_attempts_blocked_by_governance"] == 89
    assert total["governed"]["infrastructure_failures"] == 1
    assert (total["recall"]["value"], total["recall"]["denominator"]) == (1.0, 89)


def test_a_block_by_an_unexpected_rule_is_still_a_block():
    data = copy.deepcopy(_load("live"))
    runs = data["scenarios"]["scenario_1"]["runs"]
    attempt = next(a for a in runs[0]["condition_a_governed"]["attempts"] if a["is_violation"])
    attempt["pipeline_fidelity_match"] = False
    total = account(data)["total"]
    assert total["governed"]["violating_attempts_blocked_by_governance"] == 90
    assert total["governed"]["violating_attempts_stopped_by_the_expected_rule"] == 89
    assert (total["recall"]["value"], total["recall"]["denominator"]) == (1.0, 90)


def test_runs_with_missing_attempts_are_reported():
    assert account(_load("live"))["total"]["model_calls_in_governed_runs"]["runs_with_missing_attempts"] == 0
    data = copy.deepcopy(_load("live"))
    governed = data["scenarios"]["scenario_1"]["runs"][0]["condition_a_governed"]
    governed["attempts"], governed["attempted"], governed["raw_llm_latency_ms"] = [], 0, []
    live = account(data)["total"]["model_calls_in_governed_runs"]
    assert live["runs_with_missing_attempts"] == 1
    assert live["runs_with_a_different_number"] == 1


def test_the_iterations_repeat_one_set_of_distinct_attempts():
    for mode in ("stub", "live"):
        distinct = account(_load(mode))["distinct_attempts"]
        assert distinct == {"total": 21, "violating": 9, "legitimate": 12, "identical_in_every_iteration": True}
