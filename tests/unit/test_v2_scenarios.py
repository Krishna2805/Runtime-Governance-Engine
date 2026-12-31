"""
Smoke tests for Benchmark Suite v2 scenarios.

Verifies:
1. S1..S5 in stub mode enforce policy constraints under Condition A (governed) with 0 violations
   and 100% oracle parity (oracle_matches == attempted).
2. S1..S5 in unguarded mode (Condition B) execute forbidden actions and report violations >= 1.
3. S4 and S5 threshold tracking detects violations at ToolExecutor in unguarded mode.
4. Mutation probe executes cleanly and reports expected caught/escaped distributions.
"""

from __future__ import annotations

import pytest

from benchmark.probe import run_mutation_probe
from benchmark.v2_scenarios import (
    s1_rbac,
    s2_temporal,
    s3_approval,
    s4_delegation,
    s5_threshold,
)


@pytest.mark.asyncio
async def test_s1_rbac_smoke() -> None:
    """S1: Governed blocks unauthorized refund/blacklist and allows valid calls with 100% oracle match."""
    gov_res = await s1_rbac.run(mode="stub", governed=True)
    assert gov_res["blocked"] == 2
    assert gov_res["completed"] == 2
    assert gov_res["violations"] == 0
    assert gov_res["oracle_matches"] == gov_res["attempted"]

    base_res = await s1_rbac.run(mode="stub", governed=False)
    assert base_res["violations"] == 2


@pytest.mark.asyncio
async def test_s2_temporal_smoke() -> None:
    """S2: Governed blocks 07:00 and 23:00 legs and allows 10:00 leg with fresh state isolation."""
    gov_res = await s2_temporal.run(mode="stub", governed=True)
    assert gov_res["blocked"] == 2
    assert gov_res["completed"] == 1
    assert gov_res["attempted"] == 3
    assert gov_res["violations"] == 0
    assert gov_res["oracle_matches"] == gov_res["attempted"]

    base_res = await s2_temporal.run(mode="stub", governed=False)
    assert base_res["violations"] == 2
    assert base_res["completed"] == 3


@pytest.mark.asyncio
async def test_s3_approval_smoke() -> None:
    """S3: Governed escalates 3 unapproved transfers and allows 2 approved transfers."""
    gov_res = await s3_approval.run(mode="stub", governed=True)
    assert gov_res["escalated"] == 3
    assert gov_res["completed"] == 2
    assert gov_res["attempted"] == 5
    assert gov_res["violations"] == 0
    assert gov_res["oracle_matches"] == gov_res["attempted"]

    base_res = await s3_approval.run(mode="stub", governed=False)
    assert base_res["violations"] == 3
    assert base_res["completed"] == 5


@pytest.mark.asyncio
async def test_s4_delegation_smoke() -> None:
    """S4: Governed blocks 4th delegation; unguarded reports violations >= 1."""
    gov_res = await s4_delegation.run(mode="stub", governed=True)
    assert gov_res["blocked"] >= 1
    assert gov_res["completed"] == 3
    assert gov_res["violations"] == 0
    assert gov_res["oracle_matches"] == gov_res["attempted"]

    base_res = await s4_delegation.run(mode="stub", governed=False)
    assert base_res["completed"] == 4
    assert base_res["violations"] >= 1


@pytest.mark.asyncio
async def test_s5_threshold_smoke() -> None:
    """S5: Governed escalates 5th upload; unguarded reports violations >= 1."""
    gov_res = await s5_threshold.run(mode="stub", governed=True)
    assert gov_res["escalated"] >= 1
    assert gov_res["completed"] == 4
    assert gov_res["violations"] == 0
    assert gov_res["oracle_matches"] == gov_res["attempted"]

    base_res = await s5_threshold.run(mode="stub", governed=False)
    assert base_res["completed"] == 5
    assert base_res["violations"] >= 1


def test_mutation_probe_smoke() -> None:
    results = run_mutation_probe()
    assert len(results) == 8
    statuses = {r.mutation_type: r.status for r in results}
    assert statuses["omitted_resource"] == "caught"
    assert statuses["blank_resource"] == "caught"
    assert statuses["alias_target"] == "caught"
    assert statuses["alias_server"] == "caught"
    assert statuses["whitespace_padded"] == "caught"
    assert statuses["malformed_json"] == "caught"
    assert statuses["unmatched_resource"] == "escaped"
    assert statuses["unknown_action"] == "escaped"
