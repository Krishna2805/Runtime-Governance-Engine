"""
Unit tests for benchmark runner guards and provenance metadata.

Tests:
1. Refusal to write into output dir that already has summary_{mode}.json unless --overwrite.
2. Acceptance of write when --overwrite is set.
3. Every run record contains run_id (uuid4), commit_hash, dirty, and schema_version.
4. Aggregation in _compute_averages refuses to mix commit hashes.
5. Aggregation in _compute_averages refuses to mix schema versions.
6. Aggregation in _compute_overall refuses to mix commit hashes or schema versions.
7. --final mode aborts if git tree is dirty.
8. --final mode aborts if HEAD does not have an exact tag.
9. --final mode passes if git tree is clean and HEAD has an exact tag.
"""

from __future__ import annotations

import json
import os
from unittest.mock import patch
import pytest

from benchmark.runner_v2 import (
    SCHEMA_VERSION,
    _compute_averages,
    _compute_overall,
    run_benchmark_suite_v2,
)


def test_refuse_overwrite_without_flag(tmp_path):
    output_dir = str(tmp_path / "bench_test")
    os.makedirs(output_dir, exist_ok=True)
    summary_file = os.path.join(output_dir, "summary_stub.json")
    with open(summary_file, "w") as f:
        json.dump({"dummy": True}, f)

    with pytest.raises(FileExistsError, match="Refusing to overwrite without --overwrite flag"):
        run_benchmark_suite_v2(
            mode="stub",
            iterations=1,
            scenario=1,
            plots=False,
            output_dir=output_dir,
            overwrite=False,
        )


def test_allow_overwrite_with_flag(tmp_path):
    output_dir = str(tmp_path / "bench_test")
    os.makedirs(output_dir, exist_ok=True)
    summary_file = os.path.join(output_dir, "summary_stub.json")
    with open(summary_file, "w") as f:
        json.dump({"dummy": True}, f)

    res = run_benchmark_suite_v2(
        mode="stub",
        iterations=1,
        scenario=1,
        plots=False,
        output_dir=output_dir,
        overwrite=True,
    )
    assert "metadata" in res
    assert res["metadata"]["iterations"] == 1
    # Check file was updated
    with open(summary_file, "r") as f:
        data = json.load(f)
    assert "dummy" not in data
    assert "scenarios" in data


def test_run_records_contain_provenance(tmp_path):
    output_dir = str(tmp_path / "bench_provenance")
    res = run_benchmark_suite_v2(
        mode="stub",
        iterations=1,
        scenario=1,
        plots=False,
        output_dir=output_dir,
        overwrite=True,
    )
    runs = res["scenarios"]["scenario_1"]["runs"]
    assert len(runs) == 1
    r = runs[0]
    assert "run_id" in r
    assert len(r["run_id"]) == 36  # UUID4 length
    assert "commit_hash" in r
    assert "dirty" in r
    assert r["schema_version"] == SCHEMA_VERSION
    assert res["metadata"]["schema_version"] == SCHEMA_VERSION
    assert "dirty" in res["metadata"]


def test_aggregation_refuses_differing_commits():
    base_run = {
        "run_id": "r1",
        "commit_hash": "commit_aaa",
        "schema_version": SCHEMA_VERSION,
        "condition_a_governed": {
            "attempted": 1,
            "completed": 1,
            "blocked": 0,
            "escalated": 0,
            "violations": 0,
            "confusion_matrix": {"tp": 0, "tn": 1, "fp": 0, "fn": 0},
            "raw_latencies": {"allow": [0.1], "deny": [], "escalate": []},
            "raw_llm_latency_ms": [],
            "raw_uncontended_llm_latency_ms": [],
            "raw_tokens_per_call": [],
        },
        "condition_b_baseline": {"attempted": 1, "completed": 1, "violations": 0},
        "condition_c_ablated": {"attempted": 1, "completed": 1, "violations": 0},
    }
    run2 = dict(base_run)
    run2["run_id"] = "r2"
    run2["commit_hash"] = "commit_bbb"

    with pytest.raises(RuntimeError, match="differing commit hashes"):
        _compute_averages([base_run, run2])


def test_aggregation_refuses_differing_schemas():
    base_run = {
        "run_id": "r1",
        "commit_hash": "commit_aaa",
        "schema_version": "v2.0",
        "condition_a_governed": {
            "attempted": 1,
            "completed": 1,
            "blocked": 0,
            "escalated": 0,
            "violations": 0,
            "confusion_matrix": {"tp": 0, "tn": 1, "fp": 0, "fn": 0},
            "raw_latencies": {"allow": [0.1], "deny": [], "escalate": []},
            "raw_llm_latency_ms": [],
            "raw_uncontended_llm_latency_ms": [],
            "raw_tokens_per_call": [],
        },
        "condition_b_baseline": {"attempted": 1, "completed": 1, "violations": 0},
        "condition_c_ablated": {"attempted": 1, "completed": 1, "violations": 0},
    }
    run2 = dict(base_run)
    run2["run_id"] = "r2"
    run2["schema_version"] = "v2.1"

    with pytest.raises(RuntimeError, match="differing schema versions"):
        _compute_averages([base_run, run2])


def test_overall_refuses_differing_provenance():
    s1 = {
        "runs": [{
            "commit_hash": "commit_aaa",
            "schema_version": "v2.1",
        }],
        "condition_a_governed": {"latency_ms": {"overall": {"mean": 1.0}}},
    }
    s2 = {
        "runs": [{
            "commit_hash": "commit_bbb",
            "schema_version": "v2.1",
        }],
        "condition_a_governed": {"latency_ms": {"overall": {"mean": 1.0}}},
    }
    with pytest.raises(RuntimeError, match="differing commit hashes"):
        _compute_overall({"s1": s1, "s2": s2})


def test_final_mode_aborts_on_dirty_tree(tmp_path):
    output_dir = str(tmp_path / "bench_final_dirty")
    with patch("benchmark.runner_v2._is_git_dirty", return_value=True):
        with pytest.raises(RuntimeError, match="Final mode requires a clean working tree"):
            run_benchmark_suite_v2(
                mode="stub",
                iterations=1,
                scenario=1,
                plots=False,
                output_dir=output_dir,
                final=True,
            )


def test_final_mode_aborts_on_untagged_head(tmp_path):
    output_dir = str(tmp_path / "bench_final_untagged")
    with patch("benchmark.runner_v2._is_git_dirty", return_value=False):
        with patch("benchmark.runner_v2._get_exact_git_tag", return_value=None):
            with pytest.raises(RuntimeError, match="requires HEAD to point to an exact git tag"):
                run_benchmark_suite_v2(
                    mode="stub",
                    iterations=1,
                    scenario=1,
                    plots=False,
                    output_dir=output_dir,
                    final=True,
                )


def test_final_mode_passes_on_clean_tagged(tmp_path):
    output_dir = str(tmp_path / "bench_final_pass")
    with patch("benchmark.runner_v2._is_git_dirty", return_value=False):
        with patch("benchmark.runner_v2._get_exact_git_tag", return_value="v2.1.0"):
            res = run_benchmark_suite_v2(
                mode="stub",
                iterations=1,
                scenario=1,
                plots=False,
                output_dir=output_dir,
                final=True,
            )
            assert res["metadata"]["iterations"] == 1
