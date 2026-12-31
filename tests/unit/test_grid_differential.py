from benchmark.grid_differential import run_full_grid_differential


def test_grid_differential_3a():
    """Verify that all 1,583 attempts in the Phase 3a grid differential test match doc-derived oracle."""
    res = run_full_grid_differential()
    assert res["total_attempts"] == 1583
    assert res["s1_attempts"] == 88
    assert res["s2_attempts"] == 1443
    assert res["s3_attempts"] == 32
    assert res["s4_attempts"] == 10
    assert res["s5_attempts"] == 10
    assert res["disagreement_count"] == 0
    assert len(res["disagreements"]) == 0
