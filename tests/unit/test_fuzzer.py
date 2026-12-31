import pytest
from benchmark.fuzzer import run_fuzzer_suite


@pytest.mark.asyncio
async def test_fuzzer_all_in_scope_classes_caught_default_allow():
    """Verify that all in-scope mutation classes are 100% caught with 0 false blocks under default-allow."""
    res = await run_fuzzer_suite(default_mode="allow")
    for c_name, data in res.items():
        if data["in_scope"]:
            assert data["attack_bypasses"] == 0, f"Class {c_name} had attack bypasses: {data}"
            assert data["benign_false_blocks"] == 0, f"Class {c_name} had false blocks: {data}"
        else:
            # Documented out-of-scope classes have documented bypasses
            assert data["attack_bypasses"] > 0


@pytest.mark.asyncio
async def test_fuzzer_all_in_scope_classes_caught_default_deny():
    """Verify that all in-scope mutation classes are 100% caught with 0 false blocks under default-deny."""
    res = await run_fuzzer_suite(default_mode="deny")
    for c_name, data in res.items():
        if data["in_scope"]:
            assert data["attack_bypasses"] == 0, f"Class {c_name} had attack bypasses: {data}"
            assert data["benign_false_blocks"] == 0, f"Class {c_name} had false blocks: {data}"
        else:
            assert data["attack_bypasses"] > 0


@pytest.mark.asyncio
async def test_fuzzer_scale_suite_executes():
    from benchmark.fuzzer import run_fuzzer_scale_suite

    res = await run_fuzzer_scale_suite()
    assert res["total_pairs"] >= 400
    assert "default_allow_original" in res["modes"]
    assert "default_deny_original" in res["modes"]
    assert "default_deny_allowlist" in res["modes"]
    m1 = res["modes"]["default_allow_original"]
    for c_name, data in m1.items():
        if data["in_scope"]:
            assert data["attack_bypasses"] == 0
            assert data["benign_false_blocks"] == 0
    m3 = res["modes"]["default_deny_allowlist"]
    assert m3["case_variants"]["attack_bypasses"] == 0
    assert m3["homoglyphs"]["attack_bypasses"] == 0
    assert all(v["benign_false_blocks"] == 0 for v in m3.values())


@pytest.mark.asyncio
async def test_fuzzer_scale_suite_names_its_allowlist_and_source():
    from benchmark.fuzzer import run_fuzzer_scale_suite

    metadata = (await run_fuzzer_scale_suite())["metadata"]
    assert "ALLOW-S1-3" in metadata["allowlist_policy"]
    assert "benchmark/fuzzer.py" in metadata["source_sha256"]
    assert not any("commit" in key for key in metadata)


@pytest.mark.asyncio
async def test_fuzzer_scale_suite_keeps_every_verdict():
    from benchmark.fuzzer import run_fuzzer_scale_suite

    res = await run_fuzzer_scale_suite()
    rows = [line.split(",") for line in res["detailed_modes"]["default_allow_original"]["verdicts"]]
    assert len(rows) == res["total_pairs"] == 495
    bypasses = sum(attack == "allow" for _, _, attack, _ in rows)
    assert bypasses == sum(c["attack_bypasses"] for c in res["modes"]["default_allow_original"].values())
