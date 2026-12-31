"""
AGSL CLI — validate policy files and check queries from the command line.

Usage:
    python -m agsl validate --policy <file>
    python -m agsl check --policy <file> --agent <id> --action <act> --resource <res>

OWNERSHIP: Member 1 (Language Track).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agsl.engine import PolicyEngine
from agsl.parser import AGSLParseError, AGSLSemanticError, parse_policy
from agsl.rules import Rule
from shared.models import PolicyDecision, PolicyQuery, make_default_context


def _load_rules(policy_path: str) -> list[Rule]:
    """Read a policy file and parse its AGSL contents into rules.

    Raises AGSLParseError / AGSLSemanticError on bad input.
    """
    path = Path(policy_path)
    if not path.exists():
        print(f"Error: policy file not found: {path}", file=sys.stderr)
        sys.exit(1)

    text = path.read_text(encoding="utf-8")
    return parse_policy(text)


# ======================================================================
# validate sub-command
# ======================================================================

def cmd_validate(args: argparse.Namespace) -> None:
    """Parse the policy file and report errors with line numbers."""
    try:
        rules = _load_rules(args.policy)
    except (AGSLParseError, AGSLSemanticError) as exc:
        print(f"INVALID — {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"OK — {len(rules)} rule(s) parsed successfully.")
    for rule in rules:
        print(f"  [{rule.id}] {rule.principal} {rule.verb} {rule.action} "
              f"ON {rule.resource} -> {rule.effect}")


# ======================================================================
# check sub-command
# ======================================================================

def cmd_check(args: argparse.Namespace) -> None:
    """Evaluate a query against the policy and print the decision as JSON."""
    try:
        rules = _load_rules(args.policy)
    except (AGSLParseError, AGSLSemanticError) as exc:
        print(f"INVALID POLICY — {exc}", file=sys.stderr)
        sys.exit(1)

    engine = PolicyEngine(rules)
    context = make_default_context()

    query = PolicyQuery(
        agent_id=args.agent,
        action=args.action,
        resource=args.resource,
        context=context,
    )

    decision: PolicyDecision = engine.check(query)

    output = {
        "decision": decision.decision,
        "policy_ids": decision.policy_ids,
        "message": decision.message,
    }
    print(json.dumps(output, indent=2))


# ======================================================================
# Argument parser
# ======================================================================

def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="agsl",
        description="AGSL Policy Tool — validate and evaluate governance policies.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # -- validate ------------------------------------------------------
    p_validate = subparsers.add_parser(
        "validate",
        help="Parse a policy file and report errors.",
    )
    p_validate.add_argument(
        "--policy", required=True,
        help="Path to the AGSL policy file.",
    )
    p_validate.set_defaults(func=cmd_validate)

    # -- check ---------------------------------------------------------
    p_check = subparsers.add_parser(
        "check",
        help="Evaluate a query against a policy file.",
    )
    p_check.add_argument("--policy", required=True, help="Path to the AGSL policy file.")
    p_check.add_argument("--agent", required=True, help="Agent ID (principal).")
    p_check.add_argument("--action", required=True, help="Action name.")
    p_check.add_argument("--resource", required=True, help="Resource name.")
    p_check.set_defaults(func=cmd_check)

    return parser


def main() -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
