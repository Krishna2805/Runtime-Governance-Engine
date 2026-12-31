"""Tests for the in-house mutation tool (benchmark/ast_mutator.py)."""

from __future__ import annotations

import ast
import copy
import hashlib
from pathlib import Path

import pytest

from benchmark import ast_mutator as am

REPO = Path(__file__).resolve().parents[2]


def _mutated_sources(source: str, filename: str = "agsl/sample.py") -> list[str]:
    tree = ast.parse(source)
    out = []
    for _, mutate in am.MutationVisitor(filename).collect(tree):
        out.append(ast.unparse(ast.fix_missing_locations(mutate(copy.deepcopy(tree)))))
    return out


# Padding: integer constants on the first five lines are skipped by design.
PAD = "\n" * 6


def test_each_comparison_on_a_shared_line_is_mutated_separately():
    sources = _mutated_sources(PAD + "def f(a, b, c, d):\n    return (a != b) == (c != d)\n")
    assert "    return (a == b) == (c != d)" in "\n".join(sources)
    assert "    return (a != b) == (c == d)" in "\n".join(sources)


def test_not_removal_removes_only_the_targeted_not():
    sources = _mutated_sources(PAD + "def f(a, b):\n    return [not a, not b]\n")
    bodies = {s.splitlines()[-1].strip() for s in sources}
    assert bodies == {"return [a, not b]", "return [not a, b]"}


def test_each_boolean_constant_on_a_shared_line_is_swapped_separately():
    sources = _mutated_sources(PAD + "def f(g):\n    return g(False, False)\n")
    bodies = {s.splitlines()[-1].strip() for s in sources}
    assert bodies == {"return g(True, False)", "return g(False, True)"}


@pytest.mark.parametrize("target", am.TARGET_FILES)
def test_real_targets_yield_distinct_programs_that_differ_from_the_original(target):
    source = (REPO / target).read_text(encoding="utf-8")
    sources = _mutated_sources(source, target)
    assert len(sources) == len(set(sources))
    assert ast.unparse(ast.parse(source)) not in sources


def test_differential_verifier_builds_its_reference_from_the_given_original_source():
    """The reference must not come from whatever is on disk or cached in sys.modules."""
    original = (REPO / "agsl/engine.py").read_text(encoding="utf-8")
    changed = original.replace("'deny': 2", "'deny': -5")
    assert changed != original

    verdict, _ = am._run_differential_verifier("agsl/engine.py", original, changed, num_queries=2000)
    assert verdict == "diverges"
    verdict, _ = am._run_differential_verifier("agsl/engine.py", changed, changed, num_queries=2000)
    assert verdict == "no_divergence_on_generated_inputs"


def test_differential_verifier_uses_the_given_rules_source_on_both_sides():
    original = (REPO / "agsl/rules.py").read_text(encoding="utf-8")
    changed = original.replace("if self.principal != 'EVERYONE'", "if self.principal == 'EVERYONE'")
    if changed == original:
        changed = original.replace('if self.principal != "EVERYONE"', 'if self.principal == "EVERYONE"')
    assert changed != original

    verdict, _ = am._run_differential_verifier("agsl/rules.py", original, changed, num_queries=2000)
    assert verdict == "diverges"
    verdict, _ = am._run_differential_verifier("agsl/rules.py", changed, changed, num_queries=2000)
    assert verdict == "no_divergence_on_generated_inputs"


@pytest.mark.parametrize("mutant_id", ["MUT-ENGINE-005", "MUT-ENGINE-016", "MUT-ENGINE-033", "MUT-ENGINE-034"])
def test_differential_queries_reach_the_early_exit(mutant_id):
    """Removing the early exit changes the reported rule when a later rule cannot be evaluated."""
    original = (REPO / "agsl/engine.py").read_text(encoding="utf-8")
    tree = ast.parse(original)
    mutate = next(fn for m, fn in am.MutationVisitor("agsl/engine.py").collect(tree) if m.id == mutant_id)
    mutated = ast.unparse(ast.fix_missing_locations(mutate(copy.deepcopy(tree))))
    verdict, _ = am._run_differential_verifier("agsl/engine.py", original, mutated)
    assert verdict == "diverges"


def test_changed_text_reports_the_mutated_expression_even_after_comments_shift_lines():
    source = PAD + "# a comment\n\n\ndef f(a, b):\n    # another\n    return a == b\n"
    tree = ast.parse(source)
    _, mutate = am.MutationVisitor("agsl/sample.py").collect(tree)[0]
    mutated = ast.unparse(mutate(copy.deepcopy(tree)))
    assert am._changed_text(ast.unparse(tree), mutated) == ("return a == b", "return a != b")


def test_suite_runs_in_a_copy_and_never_writes_to_the_working_tree(monkeypatch):
    target = REPO / "governance/state.py"
    before = hashlib.sha256(target.read_bytes()).hexdigest()
    stat_before = target.stat().st_mtime_ns

    report = am.run_mutation_suite(
        target_files=["governance/state.py"], max_mutants_per_file=2, timeout_s=120.0
    )

    assert hashlib.sha256(target.read_bytes()).hexdigest() == before
    assert target.stat().st_mtime_ns == stat_before
    assert report["overall"]["total_mutants"] == 2
    assert report["metadata"]["isolated_copy"] is True
    assert report["metadata"]["baseline_passed"] is True
    assert report["metadata"]["tests_left_out"] == []
    assert report["metadata"]["python_hash_seed"] == "0"
    hashes = report["metadata"]["source_sha256"]
    assert {"governance/state.py", "tests/unit/test_state.py", "benchmark/fast_oracle.py"} <= set(hashes)
    assert "environment" in report["metadata"]
    assert not any("excluding" in key for key in report["overall"])


def test_every_test_process_uses_the_same_hash_seed():
    """Set order depends on the seed, and one mutant picks an element of a set."""
    assert am._subprocess_env("somewhere", "7")["PYTHONHASHSEED"] == "7"


def test_tests_can_be_left_out_to_score_an_earlier_suite():
    file, one_test = "tests/unit/test_engine_survivors.py", "tests/unit/test_engine.py::test_x"
    commands = am._pytest_commands("agsl/engine.py", [file, one_test])
    assert len(commands) == 1
    assert commands[0][3] == "tests/unit/test_engine.py"
    assert commands[0][-2:] == ["--deselect", one_test]


def test_leaving_out_a_test_that_does_not_exist_is_an_error():
    with pytest.raises(ValueError, match="no such test"):
        am.run_mutation_suite(target_files=["governance/state.py"], tests_left_out=["tests/unit/test_nothing.py::test_x"])


def test_suite_refuses_to_score_mutants_when_the_unmutated_tests_fail(monkeypatch):
    monkeypatch.setitem(am.UNIT_TEST_MAP, "governance/state.py", ["tests/unit/does_not_exist.py"])
    with pytest.raises(RuntimeError, match="unmutated"):
        am.run_mutation_suite(
            target_files=["governance/state.py"], max_mutants_per_file=1, timeout_s=120.0
        )
