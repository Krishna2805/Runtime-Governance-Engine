"""Tests for the shared AGSL / Cedar / Rego timing harness (benchmark/policy_comparison.py)."""

from __future__ import annotations

import asyncio
import inspect
import logging

import pytest

from benchmark import policy_comparison as pc
from benchmark import probe


@pytest.fixture(scope="module")
def trial():
    return asyncio.run(pc.run_single_process_trial(iterations=20, warmup=5))


@pytest.mark.parametrize("scenario,expected", [("S1", "deny"), ("S2", "allow"), ("S3", "allow"), ("S4", "allow")])
def test_every_engine_and_the_hook_are_timed_on_the_same_decision(trial, scenario, expected):
    decisions = trial[scenario]["decisions"]
    assert set(decisions) == set(trial[scenario]["latencies_us"])
    assert decisions == {engine: {expected: 20} for engine in decisions}


def test_timing_run_leaves_logging_as_it_found_it():
    loggers = [logging.getLogger(n) for n in ("rge.audit", "governance.handler")]
    saved = [log.level for log in loggers]
    try:
        for log in loggers:
            log.setLevel(17)
        disabled = logging.root.manager.disable
        asyncio.run(pc.run_single_process_trial(iterations=2, warmup=1))
        assert [log.level for log in loggers] == [17, 17]
        assert logging.root.manager.disable == disabled
    finally:
        for log, level in zip(loggers, saved):
            log.setLevel(level)


def test_report_gives_ratios_from_the_medians_and_names_the_conditions():
    report = pc.run_comparative_eval(iterations=20, warmup=5, runs=3)
    s1 = report["scenarios"]["S1"]
    medians = {k: v["median_p50_us"] for k, v in s1["latency_us"].items()}
    assert s1["times_agsl_engine"]["Cedar (pre-parsed)"] == pytest.approx(
        medians["Cedar (pre-parsed)"] / medians["AGSL (engine.check)"], abs=0.005
    )
    assert s1["decisions_all_runs"] == {k: {"deny": 60} for k in medians}
    raw = report["runs_raw"]
    assert len(raw) == 3
    for name, median in medians.items():
        assert median == sorted(r["S1"]["latencies_us"][name]["p50"] for r in raw)[1]
    for key in ("environment", "order", "audit_logging", "runs_in_one_process", "engine_inputs"):
        assert key in report["metadata"]


def test_probe_module_does_not_need_old_git_history():
    assert "subprocess" not in inspect.getsource(probe)


def test_grid_check_also_runs_the_agsl_policies_of_this_harness(monkeypatch):
    grid = pc.verify_grid_correctness()
    assert grid["total_disagreements"] == 0
    assert sum(grid[s]["total"] for s in ("S1", "S2", "S3", "S4")) == 1573
    assert all(grid[s]["agsl_disagreements"] == 0 for s in ("S1", "S2", "S3", "S4"))

    monkeypatch.setitem(pc.AGSL_POLICIES, "S4", pc.AGSL_POLICIES["S4"].replace(">= 3", ">= 5"))
    with pytest.raises(ValueError, match="agsl_disagreements"):
        pc.verify_grid_correctness()
