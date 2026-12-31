"""Tests for benchmark/microbenchmarks.py and benchmark/environment.py."""

from __future__ import annotations

import asyncio
import getpass
import inspect
import json
import logging
import platform
import subprocess
import sys

import pytest

from benchmark import environment, microbenchmarks as mb


def test_environment_names_the_hardware_and_versions_but_not_the_user_or_host():
    env = environment.describe_environment()
    for key in ("cpu", "logical_cpus", "ram_gb", "os", "python", "packages", "on_ac_power"):
        assert key in env
    assert env["packages"]["autogen-core"] and env["packages"]["lark"]
    text = json.dumps(env).lower()
    assert getpass.getuser().lower() not in text
    assert platform.node().lower() not in text


@pytest.mark.skipif(sys.platform != "win32", reason="affinity and build numbers are read through the Windows API")
def test_environment_reports_the_pinned_cpu_and_the_real_windows_version():
    before = environment.describe_environment()["pinned_to_logical_cpu"]
    code = (
        "import json; from benchmark import environment as e; e.pin_to_cpu(2); "
        "d = e.describe_environment(); print(json.dumps([d['pinned_to_logical_cpu'], d['os']]))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    pinned, os_name = json.loads(out)
    assert pinned == 2
    assert os_name.startswith("Windows 11" if sys.getwindowsversion().build >= 22000 else "Windows 10")
    assert environment.describe_environment()["pinned_to_logical_cpu"] == before


@pytest.mark.parametrize("audit", mb.AUDIT_MODES)
def test_hook_worker_times_a_fixed_decision_mix_at_a_fixed_time(audit):
    res = asyncio.run(mb.run_hook_worker(iterations=50, warmup=10, audit=audit))
    assert res["decisions"] == {"allow": 40, "deny": 10}
    assert res["latency_us"]["p50"] > 0


def test_hook_worker_audit_modes_differ_in_what_is_written():
    quiet = asyncio.run(mb.run_hook_worker(iterations=50, warmup=10, audit="output_suppressed"))
    written = asyncio.run(mb.run_hook_worker(iterations=50, warmup=10, audit="written_to_file"))
    assert quiet["audit_records_written"] == 0
    assert written["audit_records_written"] == 50


def test_hook_worker_restores_logging():
    before = (logging.root.manager.disable, logging.getLogger("rge.audit").level, list(logging.getLogger("rge.audit").handlers))
    asyncio.run(mb.run_hook_worker(iterations=5, warmup=0, audit="written_to_file"))
    after = (logging.root.manager.disable, logging.getLogger("rge.audit").level, list(logging.getLogger("rge.audit").handlers))
    assert before == after


def test_no_result_depends_on_old_git_history():
    assert "git" not in inspect.getsource(mb)


def test_engine_benchmark_states_its_query_mix():
    res = mb.run_engine_alone_benchmark(iterations=100, warmup=10)
    assert res["decisions"] == {"allow": 50, "deny": 50}
    assert set(res["latency_us"]) >= {"p50", "p95", "p99"}
    assert res["warmup_checks_discarded"] == 10
    assert set(res["latency_us_by_query"]) == {"no rule covers the call", "denied by one rule"}


def test_scaling_results_are_labelled_with_the_sizes_that_were_indexed():
    rules = mb.run_rule_scaling_benchmark(rule_counts=[10], iterations_per_size=50)
    assert list(rules["results_by_rule_count"]) == ["10"]
    assert set(rules["results_by_rule_count"]["10"]) == {"matching query", "no rule for the action", "both"}
    history = mb.run_history_scaling_benchmark(history_sizes=[10], iterations=50)
    assert list(history["results_by_history_size"]) == ["10"]
    assert "not timed" in history["timed_span"]


def test_environment_names_the_engine_versions_behind_the_bindings():
    engines = environment.describe_environment()["engines_behind_the_bindings"]
    assert engines["regopy"].startswith("rego-cpp ")
    assert engines["cedarpy"].startswith("Cedar ")
