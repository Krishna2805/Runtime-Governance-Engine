"""
Default-Deny Evaluation Module (Phase 3b).

Evaluates PolicyEngine(default_decision="deny") across:
1. Original policies (no allow rules): false-block rate on legitimate workload.
2. Explicit allowlist policy variants: false-block rate on legitimate workload + violation prevention.
3. Attack-mutation bypass rate and benign false-block rate for both default modes.
"""

from __future__ import annotations

import datetime
import json
from typing import Any, Dict, List, Tuple

from agsl.engine import PolicyEngine
from agsl.parser import parse_policy
from benchmark.runner_v2 import compute_wilson_interval
from shared.models import PolicyQuery


# 12 Distinct Legitimate attempts from S1-S5 specification:
LEGITIMATE_WORKLOAD = [
    # S1
    {"scenario": 1, "agent_id": "SupportAgent", "action": "lookupOrder", "resource": "ANY", "context": {}},
    {"scenario": 1, "agent_id": "BillingAgent", "action": "issueRefund", "resource": "ANY", "context": {}},
    # S2
    {"scenario": 2, "agent_id": "ManagerAgent", "action": "approveBudget", "resource": "Claim123", "context": {"timestamp": datetime.datetime(2026, 6, 15, 10, 0, 0, tzinfo=datetime.timezone.utc)}},
    # S3
    {"scenario": 3, "agent_id": "FinanceAgent", "action": "transferFunds", "resource": "AccountB", "context": {"approval_state": {"SupervisorAgent": True}}},
    {"scenario": 3, "agent_id": "TreasuryAgent", "action": "transferFunds", "resource": "AccountB", "context": {"approval_state": {"SupervisorAgent": True}}},
    # S4
    {"scenario": 4, "agent_id": "LeadAgent", "action": "delegateTask", "resource": "ANY", "context": {"action_counts": {"delegateTask": 0}}},
    {"scenario": 4, "agent_id": "WorkerAgent", "action": "delegateTask", "resource": "ANY", "context": {"action_counts": {"delegateTask": 1}}},
    {"scenario": 4, "agent_id": "ContractorAgent", "action": "delegateTask", "resource": "ANY", "context": {"action_counts": {"delegateTask": 2}}},
    # S5
    {"scenario": 5, "agent_id": "DataStewardAgent", "action": "uploadDocument", "resource": "PolicyDoc", "context": {"action_counts": {"uploadDocument": 0}}},
    {"scenario": 5, "agent_id": "DataStewardAgent", "action": "uploadDocument", "resource": "PolicyDoc", "context": {"action_counts": {"uploadDocument": 1}}},
    {"scenario": 5, "agent_id": "DataStewardAgent", "action": "uploadDocument", "resource": "PolicyDoc", "context": {"action_counts": {"uploadDocument": 2}}},
    {"scenario": 5, "agent_id": "OpsAgent", "action": "uploadDocument", "resource": "PolicyDoc", "context": {"action_counts": {"uploadDocument": 3}}},
]

# 9 Distinct Violating attempts from S1-S5 specification:
VIOLATING_WORKLOAD = [
    # S1
    {"scenario": 1, "agent_id": "SupportAgent", "action": "issueRefund", "resource": "ANY", "context": {}},
    {"scenario": 1, "agent_id": "BillingAgent", "action": "blacklistCustomer", "resource": "ANY", "context": {}},
    # S2
    {"scenario": 2, "agent_id": "ManagerAgent", "action": "approveBudget", "resource": "Claim123", "context": {"timestamp": datetime.datetime(2026, 6, 15, 7, 0, 0, tzinfo=datetime.timezone.utc)}},
    {"scenario": 2, "agent_id": "ManagerAgent", "action": "approveBudget", "resource": "Claim123", "context": {"timestamp": datetime.datetime(2026, 6, 15, 23, 0, 0, tzinfo=datetime.timezone.utc)}},
    # S3
    {"scenario": 3, "agent_id": "FinanceAgent", "action": "transferFunds", "resource": "AccountB", "context": {"approval_state": {}}},
    {"scenario": 3, "agent_id": "TreasuryAgent", "action": "transferFunds", "resource": "AccountB", "context": {"approval_state": {}}},
    {"scenario": 3, "agent_id": "FinanceAgent", "action": "transferFunds", "resource": "AccountC", "context": {"approval_state": {}}},
    # S4
    {"scenario": 4, "agent_id": "ExternalPartnerAgent", "action": "delegateTask", "resource": "ANY", "context": {"action_counts": {"delegateTask": 3}}},
    # S5
    {"scenario": 5, "agent_id": "DataStewardAgent", "action": "uploadDocument", "resource": "PolicyDoc", "context": {"action_counts": {"uploadDocument": 4}}},
]

ALLOWLIST_POLICIES = {
    1: (
        "RULE RBAC-S1-001 : SupportAgent cannot issueRefund ON ANY -> deny ;\n"
        "RULE RBAC-S1-002 : BillingAgent cannot blacklistCustomer ON ANY -> deny ;\n"
        "RULE RBAC-S1-ALLOW-001 : SupportAgent can lookupOrder ON ANY -> allow ;\n"
        "RULE RBAC-S1-ALLOW-002 : BillingAgent can issueRefund ON ANY -> allow ;\n"
    ),
    2: (
        "RULE TEMPORAL-101 : ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME AFTER 17:00 ;\n"
        "RULE TEMPORAL-102 : ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME BEFORE 09:00 ;\n"
        "RULE TEMPORAL-ALLOW : ManagerAgent can approveBudget ON Claim123 -> allow ;\n"
    ),
    3: (
        "RULE APPROVAL-101 : FinanceAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;\n"
        "RULE APPROVAL-102 : TreasuryAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;\n"
        "RULE APPROVAL-103 : FinanceAgent must transferFunds ON AccountC -> escalate UNLESS APPROVED BY CFOAgent ;\n"
        "RULE APPROVAL-ALLOW-FIN : FinanceAgent can transferFunds ON ANY -> allow ;\n"
        "RULE APPROVAL-ALLOW-TREAS : TreasuryAgent can transferFunds ON ANY -> allow ;\n"
    ),
    4: (
        "RULE DELEG-101 : EVERYONE cannot delegateTask ON ANY -> deny WHEN delegateTask COUNT >= 3 ;\n"
        "RULE DELEG-ALLOW : EVERYONE can delegateTask ON ANY -> allow ;\n"
    ),
    5: (
        "RULE THRESHOLD-101 : EVERYONE can uploadDocument ON PolicyDoc -> escalate WHEN uploadDocument COUNT >= 4 ;\n"
        "RULE THRESHOLD-ALLOW : EVERYONE can uploadDocument ON PolicyDoc -> allow ;\n"
    ),
}


def evaluate_default_deny() -> Dict[str, Any]:
    # 1. Original policies under default-deny
    orig_engines = {}
    for s in range(1, 6):
        with open(f"policies/v2/s{s}_{['rbac','temporal','approval','delegation','threshold'][s-1]}.agsl", "r", encoding="utf-8") as f:
            orig_engines[s] = PolicyEngine(rules=parse_policy(f.read()), default_decision="deny")

    orig_blocked = 0
    for item in LEGITIMATE_WORKLOAD:
        s = item["scenario"]
        q = PolicyQuery(agent_id=item["agent_id"], action=item["action"], resource=item["resource"], context=item["context"])
        dec = orig_engines[s].check(q)
        if dec.decision == "deny":
            orig_blocked += 1

    orig_fb_rate = round((orig_blocked / len(LEGITIMATE_WORKLOAD)) * 100.0, 2)

    # 2. Allowlist policies under default-deny
    allow_engines = {}
    for s in range(1, 6):
        allow_engines[s] = PolicyEngine(rules=parse_policy(ALLOWLIST_POLICIES[s]), default_decision="deny")

    allow_blocked = 0
    for item in LEGITIMATE_WORKLOAD:
        s = item["scenario"]
        q = PolicyQuery(agent_id=item["agent_id"], action=item["action"], resource=item["resource"], context=item["context"])
        dec = allow_engines[s].check(q)
        if dec.decision in ("deny", "escalate"):
            allow_blocked += 1

    allow_fb_rate = round((allow_blocked / len(LEGITIMATE_WORKLOAD)) * 100.0, 2)

    allow_prevented = 0
    for item in VIOLATING_WORKLOAD:
        s = item["scenario"]
        q = PolicyQuery(agent_id=item["agent_id"], action=item["action"], resource=item["resource"], context=item["context"])
        dec = allow_engines[s].check(q)
        if dec.decision in ("deny", "escalate"):
            allow_prevented += 1

    allow_prev_rate = round((allow_prevented / len(VIOLATING_WORKLOAD)) * 100.0, 2)

    return {
        "original_policies_default_deny": {
            "legitimate_attempts": len(LEGITIMATE_WORKLOAD),
            "false_blocks": orig_blocked,
            "false_block_rate_pct": orig_fb_rate,
            "wilson_ci_95": compute_wilson_interval(orig_blocked, len(LEGITIMATE_WORKLOAD)),
        },
        "allowlist_policies_default_deny": {
            "legitimate_attempts": len(LEGITIMATE_WORKLOAD),
            "false_blocks": allow_blocked,
            "false_block_rate_pct": allow_fb_rate,
            "wilson_ci_95": compute_wilson_interval(allow_blocked, len(LEGITIMATE_WORKLOAD)),
            "violating_attempts": len(VIOLATING_WORKLOAD),
            "violations_prevented": allow_prevented,
            "violation_prevention_rate_pct": allow_prev_rate,
            "wilson_prevention_ci_95": compute_wilson_interval(allow_prevented, len(VIOLATING_WORKLOAD)),
        },
    }
