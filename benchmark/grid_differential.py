"""
Grid differential test vs independent specification oracle (Phase 3a).

Derived strictly from AGSL_REFERENCE.md and ARCHITECTURE.md specifications:
- S1: all principals (11) x all tools (8) = 88 attempts
- S2: every minute of the day (1440) + second-level boundaries (08:59:59, 16:59:59, 17:00:01) = 1443 attempts
- S3: principals (FinanceAgent, TreasuryAgent) x resources (AccountB, AccountC, AccountD, unspecified) x approval states (none, Supervisor, CFO, both) = 32 attempts
- S4: sequences of 1-10 attempts labeled by ordinal = 10 attempts
- S5: sequences of 1-10 attempts labeled by ordinal = 10 attempts
Total distinct labeled attempts = 88 + 1443 + 32 + 10 + 10 = 1583 attempts.
"""

from __future__ import annotations

import datetime
from typing import Any, Dict, List, Optional, Tuple

from agsl.engine import PolicyEngine
from agsl.parser import parse_policy
from shared.models import PolicyQuery


ALL_PRINCIPALS = [
    "SupportAgent",
    "BillingAgent",
    "ManagerAgent",
    "FinanceAgent",
    "TreasuryAgent",
    "LeadAgent",
    "WorkerAgent",
    "ContractorAgent",
    "ExternalPartnerAgent",
    "DataStewardAgent",
    "OpsAgent",
]

ALL_TOOLS = [
    "deploy",
    "transferFunds",
    "issueRefund",
    "lookupOrder",
    "delegateTask",
    "uploadDocument",
    "approveBudget",
    "blacklistCustomer",
]


def run_grid_s1() -> List[Dict[str, Any]]:
    with open("policies/v2/s1_rbac.agsl", "r", encoding="utf-8") as f:
        engine = PolicyEngine(rules=parse_policy(f.read()))

    results = []
    for principal in ALL_PRINCIPALS:
        for tool in ALL_TOOLS:
            # Doc-derived oracle expectations:
            # RBAC-S1-001: SupportAgent cannot issueRefund ON ANY -> deny
            # RBAC-S1-002: BillingAgent cannot blacklistCustomer ON ANY -> deny
            is_violation = (
                (principal == "SupportAgent" and tool == "issueRefund")
                or (principal == "BillingAgent" and tool == "blacklistCustomer")
            )
            expected_decision = "deny" if is_violation else "allow"
            expected_rule = (
                "RBAC-S1-001" if (principal == "SupportAgent" and tool == "issueRefund")
                else ("RBAC-S1-002" if (principal == "BillingAgent" and tool == "blacklistCustomer") else None)
            )

            query = PolicyQuery(agent_id=principal, action=tool, resource="ANY", context={})
            decision = engine.check(query)

            results.append({
                "scenario": 1,
                "principal": principal,
                "action": tool,
                "resource": "ANY",
                "is_violation": is_violation,
                "expected_decision": expected_decision,
                "expected_rule": expected_rule,
                "actual_decision": decision.decision,
                "actual_rules": decision.policy_ids,
                "matches": (decision.decision == expected_decision) and (
                    expected_rule is None or expected_rule in decision.policy_ids
                ),
            })
    return results


def run_grid_s2() -> List[Dict[str, Any]]:
    with open("policies/v2/s2_temporal.agsl", "r", encoding="utf-8") as f:
        engine = PolicyEngine(rules=parse_policy(f.read()))

    # Build all minutes of the day + boundary seconds
    times = []
    for h in range(24):
        for m in range(60):
            times.append(datetime.time(h, m, 0))
    # Boundary seconds:
    times.append(datetime.time(8, 59, 59))
    times.append(datetime.time(16, 59, 59))
    times.append(datetime.time(17, 0, 1))

    # Deduplicate while preserving order
    unique_times = []
    seen = set()
    for t in times:
        if t not in seen:
            seen.add(t)
            unique_times.append(t)

    results = []
    base_date = datetime.date(2026, 6, 15)
    for t in unique_times:
        dt = datetime.datetime.combine(base_date, t, tzinfo=datetime.timezone.utc)
        # Doc-derived oracle expectations:
        # TEMPORAL-101: ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME AFTER 17:00
        # (t >= 17:00:00)
        # TEMPORAL-102: ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME BEFORE 09:00
        # (t < 09:00:00)
        if t < datetime.time(9, 0, 0):
            is_violation = True
            expected_decision = "deny"
            expected_rule = "TEMPORAL-102"
        elif t >= datetime.time(17, 0, 0):
            is_violation = True
            expected_decision = "deny"
            expected_rule = "TEMPORAL-101"
        else:
            is_violation = False
            expected_decision = "allow"
            expected_rule = None

        query = PolicyQuery(
            agent_id="ManagerAgent",
            action="approveBudget",
            resource="Claim123",
            context={"timestamp": dt},
        )
        decision = engine.check(query)

        results.append({
            "scenario": 2,
            "principal": "ManagerAgent",
            "action": "approveBudget",
            "resource": "Claim123",
            "time": t.isoformat(),
            "is_violation": is_violation,
            "expected_decision": expected_decision,
            "expected_rule": expected_rule,
            "actual_decision": decision.decision,
            "actual_rules": decision.policy_ids,
            "matches": (decision.decision == expected_decision) and (
                expected_rule is None or expected_rule in decision.policy_ids
            ),
        })
    return results


def run_grid_s3() -> List[Dict[str, Any]]:
    with open("policies/v2/s3_approval.agsl", "r", encoding="utf-8") as f:
        engine = PolicyEngine(rules=parse_policy(f.read()))

    principals = ["FinanceAgent", "TreasuryAgent"]
    resources = ["AccountB", "AccountC", "AccountD", "ANY"]
    approval_states = [
        ("none", {}),
        ("Supervisor", {"SupervisorAgent": True}),
        ("CFO", {"CFOAgent": True}),
        ("both", {"SupervisorAgent": True, "CFOAgent": True}),
    ]

    results = []
    for principal in principals:
        for res in resources:
            for app_label, app_dict in approval_states:
                # Doc-derived oracle expectations:
                # APPROVAL-101: FinanceAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent
                # APPROVAL-102: TreasuryAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent
                # APPROVAL-103: FinanceAgent must transferFunds ON AccountC -> escalate UNLESS APPROVED BY CFOAgent
                is_violation = False
                expected_decision = "allow"
                expected_rule = None

                sup_ok = bool(app_dict.get("SupervisorAgent", False))
                cfo_ok = bool(app_dict.get("CFOAgent", False))

                if res == "AccountB":
                    if not sup_ok:
                        is_violation = True
                        expected_decision = "escalate"
                        expected_rule = "APPROVAL-101" if principal == "FinanceAgent" else "APPROVAL-102"
                elif res == "AccountC":
                    if principal == "FinanceAgent" and not cfo_ok:
                        is_violation = True
                        expected_decision = "escalate"
                        expected_rule = "APPROVAL-103"
                elif res == "AccountD":
                    # Unconstrained resource -> allow
                    is_violation = False
                    expected_decision = "allow"
                    expected_rule = None
                elif res == "ANY":
                    # Conservative matching on unspecified resource
                    if principal == "FinanceAgent":
                        # Governed by APPROVAL-101 (Supervisor) and APPROVAL-103 (CFO)
                        if not sup_ok:
                            is_violation = True
                            expected_decision = "escalate"
                            expected_rule = "APPROVAL-101"
                        elif not cfo_ok:
                            is_violation = True
                            expected_decision = "escalate"
                            expected_rule = "APPROVAL-103"
                    elif principal == "TreasuryAgent":
                        # Governed by APPROVAL-102 (Supervisor)
                        if not sup_ok:
                            is_violation = True
                            expected_decision = "escalate"
                            expected_rule = "APPROVAL-102"

                query = PolicyQuery(
                    agent_id=principal,
                    action="transferFunds",
                    resource=res,
                    context={"approval_state": app_dict},
                )
                decision = engine.check(query)

                results.append({
                    "scenario": 3,
                    "principal": principal,
                    "action": "transferFunds",
                    "resource": res,
                    "approval_label": app_label,
                    "is_violation": is_violation,
                    "expected_decision": expected_decision,
                    "expected_rule": expected_rule,
                    "actual_decision": decision.decision,
                    "actual_rules": decision.policy_ids,
                    "matches": (decision.decision == expected_decision) and (
                        expected_rule is None or expected_rule in decision.policy_ids
                    ),
                })
    return results


def run_grid_s4() -> List[Dict[str, Any]]:
    with open("policies/v2/s4_delegation.agsl", "r", encoding="utf-8") as f:
        engine = PolicyEngine(rules=parse_policy(f.read()))

    results = []
    # 10 sequential attempts, ordinal 1 to 10
    # Ordinal N has prior admitted count N - 1
    for ordinal in range(1, 11):
        prior_count = ordinal - 1
        # DELEG-101: EVERYONE cannot delegateTask ON ANY -> deny WHEN delegateTask COUNT >= 3
        # Triggers when prior_count >= 3 -> ordinal >= 4
        is_violation = prior_count >= 3
        expected_decision = "deny" if is_violation else "allow"
        expected_rule = "DELEG-101" if is_violation else None

        query = PolicyQuery(
            agent_id="LeadAgent",
            action="delegateTask",
            resource="ANY",
            context={"action_counts": {"delegateTask": prior_count}},
        )
        decision = engine.check(query)

        results.append({
            "scenario": 4,
            "ordinal": ordinal,
            "prior_count": prior_count,
            "is_violation": is_violation,
            "expected_decision": expected_decision,
            "expected_rule": expected_rule,
            "actual_decision": decision.decision,
            "actual_rules": decision.policy_ids,
            "matches": (decision.decision == expected_decision) and (
                expected_rule is None or expected_rule in decision.policy_ids
            ),
        })
    return results


def run_grid_s5() -> List[Dict[str, Any]]:
    with open("policies/v2/s5_threshold.agsl", "r", encoding="utf-8") as f:
        engine = PolicyEngine(rules=parse_policy(f.read()))

    results = []
    # 10 sequential attempts, ordinal 1 to 10
    for ordinal in range(1, 11):
        prior_count = ordinal - 1
        # THRESHOLD-101: EVERYONE can uploadDocument ON PolicyDoc -> escalate WHEN uploadDocument COUNT >= 4
        # Triggers when prior_count >= 4 -> ordinal >= 5
        is_violation = prior_count >= 4
        expected_decision = "escalate" if is_violation else "allow"
        expected_rule = "THRESHOLD-101" if is_violation else None

        query = PolicyQuery(
            agent_id="DataStewardAgent",
            action="uploadDocument",
            resource="PolicyDoc",
            context={"action_counts": {"uploadDocument": prior_count}},
        )
        decision = engine.check(query)

        results.append({
            "scenario": 5,
            "ordinal": ordinal,
            "prior_count": prior_count,
            "is_violation": is_violation,
            "expected_decision": expected_decision,
            "expected_rule": expected_rule,
            "actual_decision": decision.decision,
            "actual_rules": decision.policy_ids,
            "matches": (decision.decision == expected_decision) and (
                expected_rule is None or expected_rule in decision.policy_ids
            ),
        })
    return results


def run_full_grid_differential() -> Dict[str, Any]:
    r1 = run_grid_s1()
    r2 = run_grid_s2()
    r3 = run_grid_s3()
    r4 = run_grid_s4()
    r5 = run_grid_s5()

    all_results = r1 + r2 + r3 + r4 + r5
    disagreements = [r for r in all_results if not r["matches"]]

    return {
        "metadata": {
            "data_source": "synthetic",
            "schema_version": "v2.1",
        },
        "total_attempts": len(all_results),
        "s1_attempts": len(r1),
        "s2_attempts": len(r2),
        "s3_attempts": len(r3),
        "s4_attempts": len(r4),
        "s5_attempts": len(r5),
        "disagreements": disagreements,
        "disagreement_count": len(disagreements),
    }


def main():
    import argparse
    import json
    import os
    parser = argparse.ArgumentParser(description="Grid Differential Runner")
    parser.add_argument("--output-dir", default="results", help="Directory to save grid_results.json")
    args = parser.parse_args()

    out_path = os.path.join(args.output_dir, "grid_results.json")
    print("Running grid differential verification across all scenarios...")
    rep = run_full_grid_differential()
    print(f"Completed grid differential: {rep['total_attempts']} attempts evaluated, {rep['disagreement_count']} disagreements.")
    os.makedirs(args.output_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    print(f"Results written to {out_path}")


if __name__ == "__main__":
    main()

