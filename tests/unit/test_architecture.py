"""
Architecture and dependency boundary tests for Runtime Governance Engine.

Ensures strict layering:
- Core governance/ and agsl/ packages must NOT depend on or import from demo/.
"""

from __future__ import annotations

import ast
from pathlib import Path


def test_core_packages_do_not_import_demo() -> None:
    """Assert that no module under governance/ or agsl/ imports from demo/."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    core_dirs = [repo_root / "governance", repo_root / "agsl"]

    violations: list[str] = []

    for core_dir in core_dirs:
        for py_file in core_dir.rglob("*.py"):
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_file))

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "demo" or alias.name.startswith("demo."):
                            violations.append(
                                f"{py_file.relative_to(repo_root)}:{node.lineno} "
                                f"imports '{alias.name}'"
                            )
                elif isinstance(node, ast.ImportFrom):
                    if node.module and (
                        node.module == "demo" or node.module.startswith("demo.")
                    ):
                        violations.append(
                            f"{py_file.relative_to(repo_root)}:{node.lineno} "
                            f"imports from '{node.module}'"
                        )

    assert not violations, (
        "Found forbidden demo/ imports in core governance/agsl packages:\n"
        + "\n".join(violations)
    )
