"""Tests for benchmark/concurrency_eval.py (quota boundary, reload, failed dispatch)."""

from __future__ import annotations

import pytest

from benchmark import concurrency_eval as ce


@pytest.mark.asyncio
async def test_s4_boundary_trace_counts_allowed_calls_only():
    rows = await ce.quota_boundary_trace("S4", extra_calls=2)
    assert [(r["count_before"], r["decision"], r["count_after"]) for r in rows] == [
        (0, "allow", 1), (1, "allow", 2), (2, "allow", 3), (3, "deny", 3), (3, "deny", 3),
    ]
    assert [r["delivered_to_tool"] for r in rows] == [True, True, True, False, False]


@pytest.mark.asyncio
async def test_s5_boundary_trace_queues_each_escalation_without_counting_it():
    rows = await ce.quota_boundary_trace("S5", extra_calls=2)
    assert [(r["count_before"], r["decision"], r["count_after"]) for r in rows] == [
        (0, "allow", 1), (1, "allow", 2), (2, "allow", 3), (3, "allow", 4),
        (4, "escalate", 4), (4, "escalate", 4),
    ]
    assert [r["escalations_queued"] for r in rows] == [0, 0, 0, 0, 1, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario,limit", [("S4", 3), ("S5", 4)])
@pytest.mark.parametrize("remaining", [0, 1, 3])
async def test_simultaneous_calls_deliver_exactly_the_remaining_quota(scenario, limit, remaining):
    res = await ce.simultaneous_calls(scenario, callers=20, trials=5, starting_count=limit - remaining)
    assert res["expected_delivered_per_trial"] == remaining
    assert res["delivered_per_trial"] == {str(remaining): 5}
    assert res["final_count_per_trial"] == {str(limit): 5}
    assert res["trials_over_quota"] == 0


@pytest.mark.asyncio
async def test_simultaneous_calls_report_the_verdicts_that_were_given(monkeypatch):
    """A refusal is counted by what the hook said, not by what the scenario should say."""
    policy = "RULE X : EVERYONE cannot uploadDocument ON ANY -> deny WHEN uploadDocument COUNT >= 4 ;"
    monkeypatch.setattr(ce, "_engine", lambda scenario: ce.PolicyEngine(ce.parse_policy(policy)))
    res = await ce.simultaneous_calls("S5", callers=6, trials=1)
    assert res["decisions"] == {"allow": 4, "deny": 2}


@pytest.fixture(scope="module")
def reload_run():
    return ce.reload_during_calls(calls=30_000)


def test_reload_during_calls_every_decision_follows_the_revision_it_names(reload_run):
    assert reload_run["calls"] == 30_000
    assert reload_run["reloads_applied"] > 0
    assert len(reload_run["revisions_that_decided_calls"]) > 1
    assert reload_run["decisions_that_contradict_their_revision"] == 0
    assert reload_run["count_changes_that_contradict_the_decision"] == 0
    assert sum(reload_run["state_transitions"].values()) == 30_000


def test_reload_during_calls_records_the_calls_around_each_policy_change(reload_run):
    changes = reload_run["calls_around_each_policy_change"]
    assert len(changes) == len(reload_run["revisions_that_decided_calls"]) - 1
    for change in changes:
        before, after = change["last_call_on_old_revision"], change["first_call_on_new_revision"]
        assert after["call"] == before["call"] + 1
        assert after["revision"] > before["revision"]
        for row in (before, after):
            assert set(row) == {"call", "session", "revision", "action", "count_before", "decision", "rule_id", "count_after"}


def test_reload_during_calls_keeps_a_record_of_every_call(reload_run):
    rows = reload_run["all_calls"]
    assert [r["call"] for r in rows] == list(range(30_000))
    assert sum(r["decision"] == "allow" for r in rows) == sum(
        n for step, n in reload_run["state_transitions"].items() if "allow" in step
    )


def test_expected_decision_of_a_revision():
    assert ce._expected(1, "delegateTask", 9) == ("allow", "R1-DELEGATE")
    assert ce._expected(1, "delegateTask", 10) == ("deny", "R1-LIMIT")
    assert ce._expected(2, "delegateTask", 19) == ("allow", "R2-DELEGATE")
    assert ce._expected(2, "pay", 0) == ("deny", "R2-PAY")


def test_reload_between_the_two_policy_reads_never_allows_what_neither_policy_allows():
    res = ce.reload_between_policy_reads()
    assert res["cases"] > 0
    assert res["allowed_though_neither_policy_alone_allows"] == 0
    assert sum(res["mixed_outcome_compared_with_single_policies"].values()) == res["cases"]


@pytest.mark.asyncio
async def test_a_failing_tool_consumes_quota():
    res = await ce.dispatch_failure("S4")
    assert res["tool_raises"]["successful_tool_runs"] == 0
    assert res["tool_raises"]["count_after_failures"] == 3
    assert res["tool_raises"]["next_call_decision"] == "deny"


def test_threads_with_separate_event_loops_report_over_admissions_without_assuming_none():
    res = ce.threads_sharing_one_session(threads=4, trials=20)
    assert res["trials"] == 20
    assert 0 <= res["trials_over_quota"] <= 20
    assert res["max_allowed_in_one_trial"] >= 1
    assert res["max_count_reached"] == res["starting_count"] + res["max_allowed_in_one_trial"]


def test_an_error_in_a_worker_thread_is_not_counted_as_a_denial(monkeypatch):
    async def broken(*args, **kwargs):
        raise RuntimeError("hook crashed")

    monkeypatch.setattr(ce.GovernanceHandler, "on_send", broken)
    with pytest.raises(RuntimeError, match="hook crashed"):
        ce.threads_sharing_one_session(threads=2, trials=1)


@pytest.mark.asyncio
async def test_an_unregistered_recipient_is_rejected_before_the_hook_so_no_quota_is_used():
    res = await ce.dispatch_failure("S4")
    missing = res["recipient_not_registered"]
    assert set(missing["decisions"]) == {"not evaluated"}
    assert missing["count_after_failures"] == 0
    assert "before the hook" in res["notes"]["recipient_not_registered"]
