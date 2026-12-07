from __future__ import annotations

import ast
import copy
import datetime
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

# Imported before any mutant exists, so the parser never sees mutated source.
from agsl.parser import parse_policy
from benchmark.environment import describe_environment, source_hashes
from shared.models import PolicyQuery, make_default_context

logger = logging.getLogger(__name__)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Everything the fast oracle and the targeted unit tests import.
COPIED_DIRS = ("agsl", "governance", "shared", "benchmark", "policies", "tests", "demo", "agents")

TARGET_FILES = [
    "agsl/rules.py",
    "agsl/engine.py",
    "governance/enforcement.py",
    "governance/state.py",
    "governance/handler.py",
]


@dataclass
class Mutant:
    id: str
    target_file: str
    line: int
    category: str
    description: str
    original_expr: Optional[str] = None
    mutated_expr: Optional[str] = None
    status: str = "pending"  # killed, survived, timeout, error
    kill_reason: Optional[str] = None
    verdict: Optional[str] = None  # killed, no_divergence_on_generated_inputs, diverges, unclassified, error
    evidence: Optional[str] = None
    classification: Optional[str] = None  # behavior_preserving_by_inspection, unclassified
    justification: Optional[str] = None
    duration_s: float = 0.0


class MutationVisitor:
    """Discovers mutation points in an AST."""

    def __init__(self, filename: str):
        self.filename = filename
        self.mutants: List[Tuple[Mutant, Callable[[ast.AST], ast.AST]]] = []
        self._counter = 0

    def _next_id(self, category: str) -> str:
        self._counter += 1
        base = os.path.basename(self.filename).replace(".py", "")
        return f"MUT-{base.upper()}-{self._counter:03d}"

    def _add(self, category: str, short: str, lineno: int, description: str, mutate: Callable[[ast.AST], ast.AST]) -> None:
        mut = Mutant(
            id=self._next_id(short),
            target_file=self.filename,
            line=lineno,
            category=category,
            description=description,
        )
        self.mutants.append((mut, mutate))

    def collect(self, tree: ast.AST) -> List[Tuple[Mutant, Callable[[ast.AST], ast.AST]]]:
        """Collect mutation points.

        Each mutator finds its target by position in ``ast.walk`` order, which a deep copy
        preserves. Matching by line number would hit the first candidate on a shared line
        and silently generate the same program twice.
        """
        for index, node in enumerate(ast.walk(tree)):
            lineno = getattr(node, "lineno", 0)

            # 1. Comparison operator flips
            if isinstance(node, ast.Compare):
                for op_index, op in enumerate(node.ops):
                    new_op = self._flip_cmp_op(op)
                    if new_op:
                        self._add(
                            "comparison_flip", "cmp", lineno,
                            f"Flip {type(op).__name__} -> {new_op.__name__} at line {lineno}",
                            self._edit(index, lambda n, i=op_index, cls=new_op: n.ops.__setitem__(i, cls())),
                        )

            # 2. BoolOp flips (and <-> or)
            elif isinstance(node, ast.BoolOp):
                new_op = ast.Or if isinstance(node.op, ast.And) else ast.And
                self._add(
                    "bool_op_flip", "bool", lineno,
                    f"Flip {type(node.op).__name__} -> {new_op.__name__} at line {lineno}",
                    self._edit(index, lambda n, cls=new_op: setattr(n, "op", cls())),
                )

            # 3. UnaryOp Not removal
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                self._add(
                    "unary_not_removal", "not", lineno,
                    f"Remove 'not' operator at line {lineno}",
                    self._remove_not(index),
                )

            # 4. Constant integers +/- 1 (the first five lines hold only the module header)
            elif isinstance(node, ast.Constant) and type(node.value) is int:
                if lineno > 5:
                    new_val = node.value + 1 if node.value >= 0 else node.value - 1
                    self._add(
                        "constant_arithmetic", "const", lineno,
                        f"Change constant int {node.value} -> {new_val} at line {lineno}",
                        self._edit(index, lambda n, v=new_val: setattr(n, "value", v)),
                    )

            # 5. Boolean constant swap (True <-> False)
            elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
                new_val = not node.value
                self._add(
                    "bool_constant_swap", "bool_const", lineno,
                    f"Swap boolean {node.value} -> {new_val} at line {lineno}",
                    self._edit(index, lambda n, v=new_val: setattr(n, "value", v)),
                )

            # 6. Delete early-return branches
            elif isinstance(node, ast.If):
                if node.body and isinstance(node.body[-1], ast.Return):
                    self._add(
                        "early_return_delete", "if_ret", lineno,
                        f"Delete early return in 'if' branch at line {lineno}",
                        self._edit(
                            index,
                            lambda n: setattr(n, "body", [ast.Pass(lineno=n.lineno, col_offset=n.col_offset)]),
                        ),
                    )

        return self.mutants

    @staticmethod
    def _edit(index: int, change: Callable[[Any], Any]) -> Callable[[ast.AST], ast.AST]:
        def mutate(root: ast.AST) -> ast.AST:
            change(list(ast.walk(root))[index])
            return root
        return mutate

    @staticmethod
    def _remove_not(index: int) -> Callable[[ast.AST], ast.AST]:
        def mutate(root: ast.AST) -> ast.AST:
            target = list(ast.walk(root))[index]

            class Replace(ast.NodeTransformer):
                def visit_UnaryOp(self, n: ast.UnaryOp) -> ast.AST:
                    if n is target:
                        return n.operand
                    return self.generic_visit(n)

            return Replace().visit(root)
        return mutate

    @staticmethod
    def _flip_cmp_op(op: ast.cmpop) -> Optional[type]:
        mapping = {
            ast.Eq: ast.NotEq,
            ast.NotEq: ast.Eq,
            ast.Lt: ast.GtE,
            ast.LtE: ast.Gt,
            ast.Gt: ast.LtE,
            ast.GtE: ast.Lt,
            ast.Is: ast.IsNot,
            ast.IsNot: ast.Is,
            ast.In: ast.NotIn,
            ast.NotIn: ast.In,
        }
        return mapping.get(type(op))


UNIT_TEST_MAP = {
    "agsl/engine.py": [
        "tests/unit/test_engine.py",
        "tests/unit/test_engine_survivors.py",
    ],
    "agsl/rules.py": [
        "tests/unit/test_rule.py",
        "tests/unit/test_rules_survivors.py",
    ],
    "governance/state.py": ["tests/unit/test_state.py"],
    "governance/enforcement.py": ["tests/unit/test_enforcement.py"],
    "governance/handler.py": [
        "tests/unit/test_handler_fail_close.py",
        "tests/unit/test_handler.py",
        "tests/unit/test_handler_survivors.py",
    ],
}

SURVIVOR_CLASSIFICATIONS = {
    "MUT-RULES-003": {
        "classification": "behavior_preserving_by_inspection",
        "justification": "Dead code guard: Rule.matches line 51 checks if self.modifier before calling _check_modifiers, ensuring self.modifier is never None when line 81 is reached.",
    },
    "MUT-RULES-036": {
        "classification": "behavior_preserving_by_inspection",
        "justification": "Dead code guard: Rule.matches line 51 checks if self.modifier before calling _check_modifiers, ensuring self.modifier is never None when lines 81-82 are reached; mutating return True to return False is unreachable.",
    },
    "MUT-ENGINE-011": {
        "classification": "behavior_preserving_by_inspection",
        "justification": "Initial accumulator sentinel: best_priority sentinel changes from -1 to -2; both are strictly less than any valid rule priority (allow=0, escalate=1, deny=2), so initial match condition behaves identically.",
    },
    "MUT-ENGINE-012": {
        "classification": "behavior_preserving_by_inspection",
        "justification": "Initial accumulator sentinel: best_specificity sentinel changes from -1 to -2; both are strictly less than any valid specificity score (minimum 2), so initial match condition behaves identically.",
    },
    "MUT-ENGINE-018": {
        "classification": "behavior_preserving_by_inspection",
        "justification": "Unreachable dictionary get fallback: PolicyDecision accepts only 'allow', 'escalate' and 'deny', all of which are present in _PRIORITY; the default fallback parameter is never used.",
    },
}


def _load_engine(rules_source: str, engine_source: str, rules: List[Any]) -> Any:
    """Build a PolicyEngine from source text, independent of the files on disk and of sys.modules."""
    saved = {name: sys.modules.get(name) for name in ("agsl.rules", "agsl.engine")}
    try:
        rules_mod = types.ModuleType("agsl.rules")
        sys.modules["agsl.rules"] = rules_mod
        exec(compile(rules_source, "agsl/rules.py", "exec"), rules_mod.__dict__)
        engine_mod = types.ModuleType("agsl.engine")
        sys.modules["agsl.engine"] = engine_mod
        exec(compile(engine_source, "agsl/engine.py", "exec"), engine_mod.__dict__)
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    fields = ("id", "principal", "verb", "action", "resource", "effect", "modifier")
    return engine_mod.PolicyEngine([rules_mod.Rule(**{f: getattr(r, f) for f in fields}) for r in rules])


def _run_differential_verifier(
    filepath: str,
    original_source: str,
    mutated_source: str,
    num_queries: int = 10_000,
) -> Tuple[str, str]:
    """Compare a mutant with the original engine on random queries.

    Both engines are built from the source text passed in. Importing the reference from
    disk instead would load the mutant, because the mutant is on disk at that moment.
    """
    import random

    if filepath not in ("agsl/engine.py", "agsl/rules.py"):
        return (
            "unclassified",
            "Differential verifier only targets agsl/engine.py and agsl/rules.py; host modules evaluated via test suite and inspection.",
        )

    rules = parse_policy("""
    RULE RBAC-1 : SupportAgent cannot issueRefund ON ANY -> deny ;
    RULE RBAC-2 : BillingAgent cannot blacklistCustomer ON ANY -> deny ;
    RULE TEMPORAL-1 : ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME AFTER 17:00 ;
    RULE EARLY-1 : ManagerAgent cannot approveBudget ON OtherRes -> deny ;
    RULE TEMPORAL-2 : EVERYONE cannot approveBudget ON OtherRes -> deny WHEN TIME AFTER 22:00 WHEN TIME BEFORE 06:00 ;
    RULE APPROVAL-1 : FinanceAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;
    RULE THRESHOLD-1 : EVERYONE cannot delegateTask ON ANY -> deny WHEN delegateTask COUNT >= 3 ;
    RULE ALLOW-1 : DeveloperAgent can deploy ON Staging -> allow ;
    RULE ALLOW-2 : EVERYONE can uploadDocument ON PublicDoc -> allow ;
    RULE THRESHOLD-2 : EVERYONE cannot uploadDocument ON PolicyDoc -> deny WHEN uploadDocument COUNT >= 5 ;
    RULE OVERLAP-1 : EVERYONE can queryStatus ON ANY -> allow ;
    RULE OVERLAP-2 : EVERYONE must queryStatus ON Staging -> escalate ;
    RULE OVERLAP-3 : SupportAgent must queryStatus ON ANY -> escalate ;
    RULE OVERLAP-4 : EVERYONE cannot queryStatus ON Staging -> deny WHEN queryStatus COUNT >= 2 ;
    RULE OVERLAP-5 : SupportAgent cannot queryStatus ON Staging -> deny WHEN queryStatus COUNT >= 4 ;
    """)

    def sibling(name: str) -> str:
        with open(os.path.join(REPO_ROOT, name), "r", encoding="utf-8") as f:
            return f.read()

    try:
        if filepath == "agsl/engine.py":
            rules_source = sibling("agsl/rules.py")
            orig_engine = _load_engine(rules_source, original_source, rules)
            mut_engine = _load_engine(rules_source, mutated_source, rules)
        else:
            engine_source = sibling("agsl/engine.py")
            orig_engine = _load_engine(original_source, engine_source, rules)
            mut_engine = _load_engine(mutated_source, engine_source, rules)

        principals = ["SupportAgent", "BillingAgent", "ManagerAgent", "FinanceAgent", "DeveloperAgent", "EVERYONE", "UnknownAgent"]
        actions = ["issueRefund", "blacklistCustomer", "approveBudget", "transferFunds", "delegateTask", "deploy", "uploadDocument", "queryStatus"]
        resources = ["ANY", "Claim123", "AccountB", "Staging", "PublicDoc", "PolicyDoc", "OtherRes"]
        boundary_times = [
            datetime.time(0, 0, 0),
            datetime.time(8, 59, 59),
            datetime.time(9, 0, 0),
            datetime.time(16, 59, 59),
            datetime.time(17, 0, 0),
            datetime.time(17, 0, 1),
            datetime.time(23, 59, 59),
        ]
        thresholds = [0, 1, 2, 3, 4, 5, 6, 7, 10]

        random.seed(42)
        for _ in range(num_queries):
            p = random.choice(principals)
            a = random.choice(actions)
            r = random.choice(resources)
            ctx = make_default_context()

            # Datetime: boundary or random, tz-aware or naive
            if random.random() < 0.4:
                t = random.choice(boundary_times)
            else:
                t = datetime.time(random.randint(0, 23), random.randint(0, 59), random.randint(0, 59))

            is_utc = random.choice([True, False])
            tz = datetime.timezone.utc if is_utc else None
            ctx["timestamp"] = datetime.datetime(2026, 6, 15, t.hour, t.minute, t.second, tzinfo=tz)

            # strict_utc True/False or omitted in context
            s_utc_mode = random.choice(["true", "false", "omitted"])
            if s_utc_mode == "true":
                ctx["strict_utc"] = True
            elif s_utc_mode == "false":
                ctx["strict_utc"] = False
            else:
                ctx.pop("strict_utc", None)

            # action_counts at every threshold (2-6) and boundaries
            ctx["action_counts"] = {a: random.choice(thresholds)}

            # approval_state combinations including missing keys
            appr_mode = random.choice(["missing", "true", "false", "other"])
            if appr_mode == "missing":
                ctx["approval_state"] = {}
            elif appr_mode == "true":
                ctx["approval_state"] = {"SupervisorAgent": True}
            elif appr_mode == "false":
                ctx["approval_state"] = {"SupervisorAgent": False}
            else:
                ctx["approval_state"] = {"OtherAgent": True}

            q = PolicyQuery(agent_id=p, action=a, resource=r, context=ctx)

            try:
                d1 = orig_engine.check(q)
            except Exception as e1:
                d1 = e1
            try:
                d2 = mut_engine.check(q)
            except Exception as e2:
                d2 = e2

            if isinstance(d1, Exception) or isinstance(d2, Exception):
                if type(d1) != type(d2) or str(d1) != str(d2):
                    return (
                        "diverges",
                        f"Divergence detected on query exception (agent={p}, action={a}, resource={r}): original={d1}, mutant={d2}",
                    )
            else:
                if (
                    d1.decision != d2.decision
                    or d1.policy_ids != d2.policy_ids
                    or d1.message != d2.message
                ):
                    return (
                        "diverges",
                        f"Divergence detected on query (agent={p}, action={a}, resource={r}): original=({d1.decision}, {d1.policy_ids}, {d1.message}), mutant=({d2.decision}, {d2.policy_ids}, {d2.message})",
                    )
        return (
            "no_divergence_on_generated_inputs",
            f"No divergence observed across {num_queries:,} randomized PolicyQueries.",
        )
    except Exception as exc:
        return ("error", f"Differential verification exception: {exc}")


def _make_isolated_copy() -> str:
    """Copy the code the tests need to a temporary folder. The working tree is never mutated."""
    root = tempfile.mkdtemp(prefix="rge_mutation_")
    ignore = shutil.ignore_patterns("__pycache__", "node_modules", "static", "recordings", ".env", ".env.*", "*.db", "*.log")
    for name in COPIED_DIRS:
        src = os.path.join(REPO_ROOT, name)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(root, name), ignore=ignore)
    shutil.copyfile(os.path.join(REPO_ROOT, "pyproject.toml"), os.path.join(root, "pyproject.toml"))
    return root


def _subprocess_env(root: str, hash_seed: str) -> Dict[str, str]:
    # PYTHONPATH puts the copy ahead of the editable install. Bytecode is off because a .pyc
    # is matched by size and whole-second mtime, and most mutants keep the file size.
    # The hash seed is fixed because set order, and with it one mutant's behaviour, depends on it.
    return {**os.environ, "PYTHONPATH": root, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": hash_seed}


def _changed_text(original: str, mutated: str) -> Tuple[str, str]:
    """Return the lines that differ between two unparsed programs, before and after."""
    import difflib

    before, after = [], []
    for line in difflib.ndiff(original.splitlines(), mutated.splitlines()):
        if line.startswith("- "):
            before.append(line[2:].strip())
        elif line.startswith("+ "):
            after.append(line[2:].strip())
    return " / ".join(before), " / ".join(after)


def _tests_for(filepath: str) -> List[str]:
    tests = UNIT_TEST_MAP.get(filepath, [])
    return [tests] if isinstance(tests, str) else list(tests)


def _pytest_commands(filepath: str, tests_left_out: List[str]) -> List[List[str]]:
    """One pytest command per test file of a target, without the test files or tests left out."""
    commands = []
    for test in _tests_for(filepath):
        if test in tests_left_out:
            continue
        command = [sys.executable, "-m", "pytest", test, "-q", "-p", "no:cacheprovider"]
        for node in tests_left_out:
            if node.startswith(test + "::"):
                command += ["--deselect", node]
        commands.append(command)
    return commands


def _check_left_out(tests_left_out: List[str]) -> None:
    for item in tests_left_out:
        path, _, name = item.partition("::")
        full = os.path.join(REPO_ROOT, path)
        found = os.path.isfile(full)
        if found and name:
            with open(full, "r", encoding="utf-8") as f:
                found = f"def {name}(" in f.read()
        if not found:
            raise ValueError(f"no such test: {item}")


def _check_baseline(
    root: str, target_files: List[str], timeout_s: float, tests_left_out: List[str], hash_seed: str
) -> None:
    """Every test must pass on the unmutated copy, and the copy must be what gets imported."""
    env = _subprocess_env(root, hash_seed)
    probe = "import agsl.rules, governance.state; print(agsl.rules.__file__); print(governance.state.__file__)"
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=root, env=env, timeout=timeout_s)
    paths = out.stdout.split("\n")[:2]
    real_root = os.path.realpath(root).lower()
    if out.returncode != 0 or not all(os.path.realpath(p.strip()).lower().startswith(real_root) for p in paths):
        raise RuntimeError(f"unmutated copy is not the code under test: {out.stdout} {out.stderr}")
    commands = [[sys.executable, "benchmark/fast_oracle.py"]]
    for target in target_files:
        commands.extend(_pytest_commands(target, tests_left_out))
    for cmd in commands:
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=root, env=env, timeout=timeout_s)
        if proc.returncode != 0:
            raise RuntimeError(f"unmutated code fails {cmd[1:]}: {(proc.stdout + proc.stderr)[-800:]}")


def run_mutation_suite(
    target_files: Optional[List[str]] = None,
    timeout_s: float = 60.0,
    max_mutants_per_file: Optional[int] = None,
    tests_left_out: Optional[List[str]] = None,
    hash_seed: str = "0",
) -> Dict[str, Any]:
    """Score the mutants. `tests_left_out` (test files or file::test) scores an earlier, smaller suite."""
    if target_files is None:
        target_files = TARGET_FILES
    left_out = list(tests_left_out or [])
    _check_left_out(left_out)
    root = _make_isolated_copy()
    try:
        _check_baseline(root, target_files, timeout_s, left_out, hash_seed)
        return _run_in_copy(root, target_files, timeout_s, max_mutants_per_file, left_out, hash_seed)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _run_in_copy(
    root: str,
    target_files: List[str],
    timeout_s: float,
    max_mutants_per_file: Optional[int],
    tests_left_out: List[str],
    hash_seed: str,
) -> Dict[str, Any]:
    env = _subprocess_env(root, hash_seed)
    all_mutants: List[Mutant] = []
    file_results: Dict[str, Dict[str, Any]] = {}

    for filepath in target_files:
        mutant_path = os.path.join(root, filepath)
        with open(mutant_path, "r", encoding="utf-8") as f:
            original_source = f.read()

        orig_tree = ast.parse(original_source)
        orig_unparsed = ast.unparse(orig_tree)
        visitor = MutationVisitor(filepath)
        mutant_pairs = visitor.collect(orig_tree)

        if max_mutants_per_file and len(mutant_pairs) > max_mutants_per_file:
            mutant_pairs = mutant_pairs[:max_mutants_per_file]

        file_mutants: List[Mutant] = []
        killed_count = 0
        survived_count = 0
        timeout_count = 0
        error_count = 0

        for mut, mutator_fn in mutant_pairs:
            t0 = time.perf_counter()
            tree_copy = copy.deepcopy(orig_tree)
            try:
                mutated_tree = mutator_fn(tree_copy)
                ast.fix_missing_locations(mutated_tree)
                mutated_source = ast.unparse(mutated_tree)
                compile(mutated_source, filepath, "exec")
            except Exception as compile_exc:
                mut.status = "error"
                mut.kill_reason = f"Mutation unparse/compile failed: {compile_exc}"
                mut.duration_s = time.perf_counter() - t0
                file_mutants.append(mut)
                error_count += 1
                continue

            mut.original_expr, mut.mutated_expr = _changed_text(orig_unparsed, mutated_source)

            try:
                with open(mutant_path, "w", encoding="utf-8") as f:
                    f.write(mutated_source)

                # 1. Run fast oracle
                cmd = [sys.executable, "benchmark/fast_oracle.py"]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, cwd=root, env=env)
                dur = time.perf_counter() - t0
                mut.duration_s = dur

                if proc.returncode != 0:
                    mut.status = "killed"
                    mut.verdict = "killed"
                    last_line = (proc.stdout.strip().splitlines() or [""])[-1]
                    err_line = (proc.stderr.strip().splitlines() or [""])[-1]
                    mut.kill_reason = last_line or err_line or f"exit code {proc.returncode}"
                    killed_count += 1
                else:
                    # 2. If fast oracle survived, run targeted unit tests in order
                    killed_by_unit = False
                    for test_cmd in _pytest_commands(filepath, tests_left_out):
                        unit_test = test_cmd[3]
                        test_proc = subprocess.run(
                            test_cmd, capture_output=True, text=True, timeout=timeout_s, cwd=root, env=env
                        )
                        if test_proc.returncode != 0:
                            mut.status = "killed"
                            mut.verdict = "killed"
                            failed_lines = [l for l in test_proc.stdout.splitlines() if "FAILED " in l]
                            if failed_lines:
                                test_name = failed_lines[0].split(" - ")[0].replace("FAILED ", "").strip()
                                mut.kill_reason = f"Killed by {unit_test} ({test_name})"
                            else:
                                mut.kill_reason = f"Killed by {unit_test}"
                            killed_count += 1
                            killed_by_unit = True
                            break

                    if not killed_by_unit:
                        # 3. Differential Verifier
                        verdict, evidence = _run_differential_verifier(filepath, original_source, mutated_source, num_queries=10_000)
                        mut.status = "survived"
                        mut.verdict = verdict
                        mut.evidence = evidence
                        if mut.id in SURVIVOR_CLASSIFICATIONS:
                            mut.classification = SURVIVOR_CLASSIFICATIONS[mut.id]["classification"]
                            mut.justification = SURVIVOR_CLASSIFICATIONS[mut.id]["justification"]
                        else:
                            mut.classification = "unclassified"
                            mut.justification = "Harness survivor lacking manual classification."
                        survived_count += 1
            except subprocess.TimeoutExpired:
                dur = time.perf_counter() - t0
                mut.duration_s = dur
                mut.status = "killed"
                mut.verdict = "killed"
                mut.kill_reason = "Timeout expired (infinite loop / deadlock)"
                timeout_count += 1
                killed_count += 1
            except Exception as run_exc:
                dur = time.perf_counter() - t0
                mut.duration_s = dur
                mut.status = "error"
                mut.kill_reason = f"Execution error: {run_exc}"
                error_count += 1
            finally:
                with open(mutant_path, "w", encoding="utf-8") as f:
                    f.write(original_source)

            file_mutants.append(mut)

        total_valid = killed_count + survived_count
        score = (killed_count / total_valid * 100.0) if total_valid > 0 else 0.0

        file_results[filepath] = {
            "total_candidates": len(mutant_pairs),
            "killed": killed_count,
            "survived": survived_count,
            "timeout": timeout_count,
            "error": error_count,
            "mutation_score_pct": score,
            "survivors": [asdict(m) for m in file_mutants if m.status == "survived"],
        }
        all_mutants.extend(file_mutants)

    overall_killed = sum(r["killed"] for r in file_results.values())
    overall_survived = sum(r["survived"] for r in file_results.values())
    overall_timeout = sum(r["timeout"] for r in file_results.values())
    overall_error = sum(r["error"] for r in file_results.values())
    total_valid = overall_killed + overall_survived
    overall_score = (overall_killed / total_valid * 100.0) if total_valid > 0 else 0.0

    no_div_count = sum(1 for m in all_mutants if m.verdict == "no_divergence_on_generated_inputs")
    diverges_count = sum(1 for m in all_mutants if m.verdict == "diverges")
    unclassified_verdict_count = sum(1 for m in all_mutants if m.verdict == "unclassified")
    error_verdict_count = sum(1 for m in all_mutants if m.verdict == "error")

    bp_count = sum(1 for m in all_mutants if m.classification == "behavior_preserving_by_inspection")
    unclassified_count = sum(1 for m in all_mutants if m.status == "survived" and m.classification != "behavior_preserving_by_inspection")
    used_tests = [t for f in target_files for t in _tests_for(f) if t not in tests_left_out]
    return {
        "metadata": {
            "data_source": "synthetic",
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "isolated_copy": True,
            "baseline_passed": True,
            "timeout_s_per_command": timeout_s,
            "differential_queries_per_survivor": 10_000,
            "tests_left_out": tests_left_out,
            "python_hash_seed": hash_seed,
            "test_files_used": ["benchmark/fast_oracle.py", *used_tests],
            "source_sha256": source_hashes(
                "benchmark/ast_mutator.py", "benchmark/fast_oracle.py", *target_files, *used_tests
            ),
            "environment": describe_environment(),
        },
        "overall": {
            "total_mutants": len(all_mutants),
            "killed": overall_killed,
            "survived": overall_survived,
            "behavior_preserving_by_inspection": bp_count,
            "unclassified_survivors": unclassified_count,
            "proven_equivalent_from_random_testing": 0,
            "no_divergence_on_generated_inputs": no_div_count,
            "diverges": diverges_count,
            "unclassified_verdict": unclassified_verdict_count,
            "error_verdicts": error_verdict_count,
            "timeout": overall_timeout,
            "error": overall_error,
            "mutation_score_pct": round(overall_score, 2),
        },
        "per_file": file_results,
        "mutants": [asdict(m) for m in all_mutants],
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="AST Mutation Testing Runner")
    parser.add_argument("--output-dir", default="results", help="Directory to save mutation_eval.json")
    parser.add_argument("--files", nargs="*", default=None, help="Specific target files to run")
    parser.add_argument("--leave-out", nargs="*", default=[], help="Test files or file::test names to leave out")
    parser.add_argument("--hash-seed", default="0", help="PYTHONHASHSEED for every test process")
    args = parser.parse_args()

    print("Starting AST mutation testing suite...")
    t_start = time.perf_counter()
    report = run_mutation_suite(target_files=args.files, tests_left_out=args.leave_out, hash_seed=args.hash_seed)
    t_end = time.perf_counter()

    print(f"\nCompleted in {t_end - t_start:.2f}s")
    print(f"Overall Mutation Score: {report['overall']['mutation_score_pct']:.1f}% ({report['overall']['killed']}/{report['overall']['killed'] + report['overall']['survived']})")
    print(f"Survivors breakdown: no_divergence={report['overall']['no_divergence_on_generated_inputs']}, diverges={report['overall']['diverges']}, unclassified={report['overall']['unclassified_verdict']}")
    for fpath, data in report["per_file"].items():
        print(f"  {fpath}: {data['mutation_score_pct']:.1f}% ({data['killed']}/{data['killed'] + data['survived']}) [survived: {data['survived']}]")

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "mutation_eval.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote report to {out_path}")

    # Also output full survivor table in JSON
    survivors = [m for m in report["mutants"] if m["status"] == "survived"]
    survivors_path = os.path.join(args.output_dir, "mutation_survivors.json")
    with open(survivors_path, "w", encoding="utf-8") as f:
        json.dump(survivors, f, indent=2)
    print(f"Wrote {len(survivors)} survivors to {survivors_path}")


if __name__ == "__main__":
    main()

