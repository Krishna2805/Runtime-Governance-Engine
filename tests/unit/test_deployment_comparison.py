"""Tests for benchmark/deployment_comparison.py: engines behind the same hook."""

from __future__ import annotations

import asyncio

import pytest

from benchmark import deployment_comparison as dc


@pytest.mark.parametrize("engine", dc.ENGINES)
def test_every_engine_gives_the_same_verdicts_behind_the_same_hook(engine):
    assert asyncio.run(dc.verdicts(engine)) == {name: (expected, rules) for name, _, _, _, expected, rules in dc.CHECK_CALLS}


def test_verdict_check_covers_every_rule():
    assert {r for *_, rules in dc.CHECK_CALLS for r in rules} == {rule_id for rule_id, _ in dc.RULES}


def test_engine_only_time_includes_both_policy_reads_of_the_hook():
    class Recorder:
        def __init__(self):
            self.calls = []

        def governs(self, principal, action):
            self.calls.append("governs")
            return True

        def check(self, query):
            self.calls.append("check")
            return dc.PolicyDecision(decision="allow", policy_ids=[], message="")

    engine = Recorder()
    dc._engine_only(engine, calls=3, warmup=1)
    assert engine.calls == ["governs", "check"] * 4


@pytest.mark.parametrize("engine", (*dc.ENGINES, "no governance"))
def test_workload_completes_every_benign_call_at_the_tool(engine):
    res = asyncio.run(dc.run_workload(engine, concurrency=4, calls=40, warmup=8))
    assert res["calls"] == 40
    assert res["tool_completions"] == 40
    assert res["blocked"] == 0
    assert res["end_to_end_us"]["p50"] > 0
    assert res["calls_per_second"] == pytest.approx(res["calls"] / res["elapsed_s"], rel=0.01)


def test_adapters_receive_the_session_state_that_the_hook_assembled():
    """The quota must come from SessionState, not from a constant in the adapter."""
    for engine in dc.ENGINES:
        decisions = asyncio.run(dc.decisions_until_quota(engine, limit=3, calls=5))
        assert decisions == ["allow", "allow", "allow", "deny", "deny"], engine
