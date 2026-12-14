"""A live iteration that raises (for example, an API error) must be reported, not counted as a clean run."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import benchmark.runner_v2 as runner
from benchmark.attempt_accounting import account
from benchmark.v2_scenarios import s1_rbac

RESULTS = Path(__file__).resolve().parents[2] / "results" / "paper_eval_v2"


def _live() -> dict:
    return json.loads((RESULTS / "summary_live.json").read_text(encoding="utf-8"))


def test_a_failed_live_iteration_is_listed_and_flagged(monkeypatch, tmp_path):
    async def raising_run(*args, **kwargs):
        raise RuntimeError("tool_use_failed: model called lookoupOrder")

    monkeypatch.setattr(s1_rbac, "run", raising_run)
    report = runner.run_benchmark_suite_v2(
        mode="live", iterations=1, scenario=1, plots=False, output_dir=str(tmp_path), groq_api_key="test-key"
    )
    failed = report["overall"]["failed_iterations"]
    assert {f["condition"] for f in failed} == {"governed", "baseline"}
    assert all("lookoupOrder" in f["error"] for f in failed)
    run = report["scenarios"]["scenario_1"]["runs"][0]
    assert run["condition_a_governed"]["iteration_failed"] and run["condition_b_baseline"]["iteration_failed"]
    saved = json.loads((tmp_path / "summary_live.json").read_text(encoding="utf-8"))
    assert saved["overall"]["failed_iterations"] == failed


def test_the_command_exits_with_an_error_when_an_iteration_failed(monkeypatch):
    monkeypatch.setattr(runner, "run_benchmark_suite_v2", lambda **kwargs: {"overall": {"failed_iterations": [{}]}})
    monkeypatch.setattr("sys.argv", ["runner_v2", "--mode", "live", "--no-plots"])
    with pytest.raises(SystemExit) as exit_info:
        runner.main()
    assert exit_info.value.code == 1


def test_a_clean_report_gets_no_failure_fields():
    assert runner._failed_iterations(_live()) == []
    assert "failed_iterations" not in _live()["overall"]


def test_accounting_reports_failed_runs_in_both_conditions():
    data = copy.deepcopy(_live())
    run = data["scenarios"]["scenario_1"]["runs"][0]
    run["condition_a_governed"].update(attempts=[], raw_llm_latency_ms=[], iteration_failed=True)
    run["condition_b_baseline"].update(attempted=0, completed=0, violations_executed=0, iteration_failed=True)
    total = account(data)["total"]
    assert total["baseline"]["runs_with_missing_attempts"] == 1
    assert total["baseline"]["failed_runs"] == 1
    assert total["governed"]["failed_runs"] == 1
    assert total["model_calls_in_governed_runs"]["runs_with_missing_attempts"] == 1
    assert total["baseline"]["attempts"] == 206


def test_accounting_has_no_rate_when_every_baseline_run_failed():
    data = copy.deepcopy(_live())
    for scenario in data["scenarios"].values():
        for run in scenario["runs"]:
            run["condition_b_baseline"].update(attempted=0, completed=0, violations_executed=0)
    assert account(data)["total"]["prevention_rate"]["value"] is None


def test_accounting_runs_on_a_folder_with_only_a_live_summary(tmp_path, monkeypatch):
    from benchmark import attempt_accounting

    (tmp_path / "summary_live.json").write_text((RESULTS / "summary_live.json").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["attempt_accounting", "--input-dir", str(tmp_path), "--output-dir", str(tmp_path)])
    attempt_accounting.main()
    out = json.loads((tmp_path / "attempt_accounting.json").read_text(encoding="utf-8"))
    assert "live" in out and "stub" not in out
