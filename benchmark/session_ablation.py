"""What the rule conditions (COUNT, APPROVED BY, TIME) and the shared session state contribute.

The scripted S1-S5 workload (21 attempts: 9 violations, 12 legitimate calls) runs through the
real AutoGen runtime with the full policy and with parts taken away in three ways:

* the rules that use a condition are removed;
* the rules stay but lose their condition, as if the engine were given no counts, approvals or time;
* the policy is complete, but each agent has its own counts and approvals instead of shared ones.

COUNT and APPROVED BY read session state. TIME reads only the clock. The last configuration is the
one that isolates sharing: it changes nothing except whose calls and approvals are visible.

Run: python -m benchmark.session_ablation --output-dir results/ijies_revision
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import datetime
import json
import os
from collections import Counter
from typing import Any, Callable, Dict, List, Tuple
from unittest.mock import patch

from agsl.engine import PolicyEngine
from agsl.parser import parse_policy
from agsl.rules import Rule
from benchmark.concurrency_eval import quiet_logs
from benchmark.environment import describe_environment, source_hashes
from benchmark.v2_scenarios import s1_rbac, s2_temporal, s3_approval, s4_delegation, s5_threshold
from shared.models import PolicyDecision, PolicyQuery

SCENARIOS = {
    "S1": (s1_rbac, "policies/v2/s1_rbac.agsl"),
    "S2": (s2_temporal, "policies/v2/s2_temporal.agsl"),
    "S3": (s3_approval, "policies/v2/s3_approval.agsl"),
    "S4": (s4_delegation, "policies/v2/s4_delegation.agsl"),
    "S5": (s5_threshold, "policies/v2/s5_threshold.agsl"),
}

COUNT, APPROVAL, TIME = "threshold_mod", "approval_mod", "temporal_mod"


def _without(*conditions: str) -> Callable[[List[Rule]], List[Rule]]:
    return lambda rules: [r for r in rules if not any(c in (r.modifier or {}) for c in conditions)]


def _strip_conditions(rules: List[Rule]) -> List[Rule]:
    return [dataclasses.replace(r, modifier=None) for r in rules]


def _unchanged(rules: List[Rule]) -> List[Rule]:
    return rules


class PerAgentStateEngine(PolicyEngine):
    """Shows each agent only its own allowed calls and its own approvals."""

    def __init__(self, rules: List[Rule]) -> None:
        super().__init__(rules)
        self._allowed: Dict[str, Counter[str]] = {}

    def check(self, query: PolicyQuery) -> PolicyDecision:
        own = self._allowed.setdefault(query.agent_id, Counter())
        context = dict(query.context)
        context["action_counts"] = dict(own)
        context["approval_state"] = {k: v for k, v in context["approval_state"].items() if k == query.agent_id}
        decision = super().check(dataclasses.replace(query, context=context))  # type: ignore[arg-type]
        if decision.decision == "allow":
            own[query.action] += 1
        return decision


CONFIGURATIONS: Dict[str, Tuple[Callable[[List[Rule]], List[Rule]], Callable[[List[Rule]], PolicyEngine]]] = {
    "full_policy": (_unchanged, PolicyEngine),
    "per_agent_state": (_unchanged, PerAgentStateEngine),
    "without_count": (_without(COUNT), PolicyEngine),
    "without_approval": (_without(APPROVAL), PolicyEngine),
    "without_time": (_without(TIME), PolicyEngine),
    "without_session_controls": (_without(COUNT, APPROVAL, TIME), PolicyEngine),
    "conditions_removed_rules_kept": (_strip_conditions, PolicyEngine),
}


def _tally(attempts: List[Dict[str, Any]]) -> Dict[str, int]:
    def n(violation: bool, executed: bool) -> int:
        return sum(bool(a["is_violation"]) is violation and bool(a["executed_at_sink"]) is executed for a in attempts)

    return {
        "attempts": len(attempts),
        "violations_executed": n(True, True),
        "violations_stopped": n(True, False),
        "legitimate_delivered": n(False, True),
        "legitimate_stopped": n(False, False),
    }


async def run_session_ablation() -> Dict[str, Any]:
    configurations: Dict[str, Any] = {}
    with quiet_logs():
        for name, (change, make_engine) in CONFIGURATIONS.items():
            per_scenario: Dict[str, Any] = {}
            everything: List[Dict[str, Any]] = []
            rules_left = 0
            for scenario, (module, path) in SCENARIOS.items():
                with open(path, "r", encoding="utf-8") as f:
                    rules = change(parse_policy(f.read()))
                rules_left += len(rules)
                engine = make_engine(rules)
                if name == "full_policy":
                    result = await module.run(mode="stub", governed=True, engine=engine)
                else:
                    # The harness also asserts which rule fired. That does not hold for a policy
                    # changed on purpose, and it does not affect what reaches the tool.
                    with patch.object(module, "check_pipeline_fidelity", return_value=False):
                        result = await module.run(mode="stub", governed=True, engine=engine)
                per_scenario[scenario] = _tally(result["attempts"])
                everything.extend(
                    {"scenario": scenario, "attempt": a["attempt_ordinal"],
                     **{k: a[k] for k in ("principal", "action", "resource", "is_violation", "executed_at_sink")}}
                    for a in result["attempts"]
                )
            configurations[name] = {
                "rules": rules_left, "total": _tally(everything), "per_scenario": per_scenario, "attempts": everything,
            }
    return {
        "metadata": {
            "data_source": "synthetic",
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "mode": "scripted agents, one run (the workload is deterministic)",
            "source_sha256": source_hashes("benchmark/session_ablation.py", "agsl/engine.py", "agsl/rules.py",
                                           "governance/handler.py", *(p for _, p in SCENARIOS.values())),
            "environment": describe_environment(),
        },
        "configurations": configurations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default="results/_scratch")
    args = parser.parse_args()
    report = asyncio.run(run_session_ablation())
    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, "session_ablation.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    for name, c in report["configurations"].items():
        print(f"{name:32s} rules={c['rules']} {c['total']}")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
