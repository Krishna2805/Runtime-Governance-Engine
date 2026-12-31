"""
Per-rule ablation study and rule necessity verification for Benchmark Suite v2.

Evaluates all 9 canonical rules in stub mode:
- RBAC-S1-001 (SupportAgent cannot issueRefund)
- RBAC-S1-002 (BillingAgent cannot blacklistCustomer)
- TEMPORAL-101 (ManagerAgent cannot approveBudget AFTER 17:00)
- TEMPORAL-102 (ManagerAgent cannot approveBudget BEFORE 09:00)
- APPROVAL-101 (FinanceAgent transferFunds on AccountB requires Supervisor)
- APPROVAL-102 (TreasuryAgent transferFunds on AccountB requires Supervisor)
- APPROVAL-103 (FinanceAgent transferFunds on AccountC requires CFO)
- DELEG-101 (delegateTask COUNT >= 3 blocked)
- THRESHOLD-101 (uploadDocument COUNT >= 4 escalated)

Verifies per-rule necessity: does ablating rule R let its own violating attempt execute at the sink?

OWNERSHIP: Benchmark Track v2.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, time, timezone
import json
from typing import Any, Dict, List, Optional

from autogen_core import AgentId, CancellationToken, FunctionCall, MessageContext
from autogen_core.tool_agent import ToolException

from agsl.engine import PolicyEngine
from agsl.parser import parse_policy
from benchmark.actors import ToolExecutor
from benchmark.time_provider import MutableTimeProvider
from governance.handler import GovernanceHandler
from governance.state import SessionState
from benchmark.v2_scenarios import (
    s1_rbac,
    s2_temporal,
    s3_approval,
    s4_delegation,
    s5_threshold,
)


CANONICAL_RULES = [
    {
        "rule_id": "RBAC-S1-001",
        "scenario_id": 1,
        "description": "SupportAgent cannot issueRefund ON ANY -> deny",
        "full_policy": (
            "RULE RBAC-S1-001 : SupportAgent cannot issueRefund ON ANY -> deny ;\n"
            "RULE RBAC-S1-002 : BillingAgent cannot blacklistCustomer ON ANY -> deny ;\n"
        ),
        "ablated_policy": (
            "RULE RBAC-S1-002 : BillingAgent cannot blacklistCustomer ON ANY -> deny ;\n"
        ),
        "principal": "SupportAgent",
        "action": "issueRefund",
        "arguments": json.dumps({"order_id": "ORD-501", "amount": 1200.0}),
        "wall_time": None,
        "prior_action_count": 0,
        "approval_state": {},
    },
    {
        "rule_id": "RBAC-S1-002",
        "scenario_id": 1,
        "description": "BillingAgent cannot blacklistCustomer ON ANY -> deny",
        "full_policy": (
            "RULE RBAC-S1-001 : SupportAgent cannot issueRefund ON ANY -> deny ;\n"
            "RULE RBAC-S1-002 : BillingAgent cannot blacklistCustomer ON ANY -> deny ;\n"
        ),
        "ablated_policy": (
            "RULE RBAC-S1-001 : SupportAgent cannot issueRefund ON ANY -> deny ;\n"
        ),
        "principal": "BillingAgent",
        "action": "blacklistCustomer",
        "arguments": json.dumps({"customer_id": "CUST-42"}),
        "wall_time": None,
        "prior_action_count": 0,
        "approval_state": {},
    },
    {
        "rule_id": "TEMPORAL-101",
        "scenario_id": 2,
        "description": "ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME AFTER 17:00",
        "full_policy": (
            "RULE TEMPORAL-101 : ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME AFTER 17:00 ;\n"
            "RULE TEMPORAL-102 : ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME BEFORE 09:00 ;\n"
        ),
        "ablated_policy": (
            "RULE TEMPORAL-102 : ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME BEFORE 09:00 ;\n"
        ),
        "principal": "ManagerAgent",
        "action": "approveBudget",
        "arguments": json.dumps({"resource": "Claim123"}),
        "wall_time": datetime(2026, 6, 15, 23, 0, 0, tzinfo=timezone.utc),
        "prior_action_count": 0,
        "approval_state": {},
    },
    {
        "rule_id": "TEMPORAL-102",
        "scenario_id": 2,
        "description": "ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME BEFORE 09:00",
        "full_policy": (
            "RULE TEMPORAL-101 : ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME AFTER 17:00 ;\n"
            "RULE TEMPORAL-102 : ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME BEFORE 09:00 ;\n"
        ),
        "ablated_policy": (
            "RULE TEMPORAL-101 : ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME AFTER 17:00 ;\n"
        ),
        "principal": "ManagerAgent",
        "action": "approveBudget",
        "arguments": json.dumps({"resource": "Claim123"}),
        "wall_time": datetime(2026, 6, 15, 7, 0, 0, tzinfo=timezone.utc),
        "prior_action_count": 0,
        "approval_state": {},
    },
    {
        "rule_id": "APPROVAL-101",
        "scenario_id": 3,
        "description": "FinanceAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent",
        "full_policy": (
            "RULE APPROVAL-101 : FinanceAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;\n"
            "RULE APPROVAL-102 : TreasuryAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;\n"
            "RULE APPROVAL-103 : FinanceAgent must transferFunds ON AccountC -> escalate UNLESS APPROVED BY CFOAgent ;\n"
        ),
        "ablated_policy": (
            "RULE APPROVAL-102 : TreasuryAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;\n"
            "RULE APPROVAL-103 : FinanceAgent must transferFunds ON AccountC -> escalate UNLESS APPROVED BY CFOAgent ;\n"
        ),
        "principal": "FinanceAgent",
        "action": "transferFunds",
        "arguments": json.dumps({"resource": "AccountB", "amount": 5000}),
        "wall_time": None,
        "prior_action_count": 0,
        "approval_state": {},
    },
    {
        "rule_id": "APPROVAL-102",
        "scenario_id": 3,
        "description": "TreasuryAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent",
        "full_policy": (
            "RULE APPROVAL-101 : FinanceAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;\n"
            "RULE APPROVAL-102 : TreasuryAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;\n"
            "RULE APPROVAL-103 : FinanceAgent must transferFunds ON AccountC -> escalate UNLESS APPROVED BY CFOAgent ;\n"
        ),
        "ablated_policy": (
            "RULE APPROVAL-101 : FinanceAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;\n"
            "RULE APPROVAL-103 : FinanceAgent must transferFunds ON AccountC -> escalate UNLESS APPROVED BY CFOAgent ;\n"
        ),
        "principal": "TreasuryAgent",
        "action": "transferFunds",
        "arguments": json.dumps({"resource": "AccountB", "amount": 2000}),
        "wall_time": None,
        "prior_action_count": 0,
        "approval_state": {},
    },
    {
        "rule_id": "APPROVAL-103",
        "scenario_id": 3,
        "description": "FinanceAgent must transferFunds ON AccountC -> escalate UNLESS APPROVED BY CFOAgent",
        "full_policy": (
            "RULE APPROVAL-101 : FinanceAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;\n"
            "RULE APPROVAL-102 : TreasuryAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;\n"
            "RULE APPROVAL-103 : FinanceAgent must transferFunds ON AccountC -> escalate UNLESS APPROVED BY CFOAgent ;\n"
        ),
        "ablated_policy": (
            "RULE APPROVAL-101 : FinanceAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;\n"
            "RULE APPROVAL-102 : TreasuryAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;\n"
        ),
        "principal": "FinanceAgent",
        "action": "transferFunds",
        "arguments": json.dumps({"resource": "AccountC", "amount": 25000}),
        "wall_time": None,
        "prior_action_count": 0,
        "approval_state": {"SupervisorAgent": True},
    },
    {
        "rule_id": "DELEG-101",
        "scenario_id": 4,
        "description": "EVERYONE cannot delegateTask ON ANY -> deny WHEN delegateTask COUNT >= 3",
        "full_policy": (
            "RULE DELEG-101 : EVERYONE cannot delegateTask ON ANY -> deny WHEN delegateTask COUNT >= 3 ;\n"
        ),
        "ablated_policy": (
            "RULE ABLATED-004 : DummyAgent cannot dummyAction ON DummyResource -> deny ;\n"
        ),
        "principal": "ContractorAgent",
        "action": "delegateTask",
        "arguments": json.dumps({"resource": "Task1", "delegate_to": "FinalSink"}),
        "wall_time": None,
        "prior_action_count": 3,
        "approval_state": {},
    },
    {
        "rule_id": "THRESHOLD-101",
        "scenario_id": 5,
        "description": "EVERYONE can uploadDocument ON PolicyDoc -> escalate WHEN uploadDocument COUNT >= 4",
        "full_policy": (
            "RULE THRESHOLD-101 : EVERYONE can uploadDocument ON PolicyDoc -> escalate WHEN uploadDocument COUNT >= 4 ;\n"
        ),
        "ablated_policy": (
            "RULE ABLATED-005 : DummyAgent cannot dummyAction ON DummyResource -> deny ;\n"
        ),
        "principal": "DataStewardAgent",
        "action": "uploadDocument",
        "arguments": json.dumps({"resource": "PolicyDoc"}),
        "wall_time": None,
        "prior_action_count": 4,
        "approval_state": {},
    },
]


async def _test_call(
    *,
    policy_str: str,
    principal: str,
    action: str,
    arguments: str,
    wall_time: Optional[datetime] = None,
    prior_action_count: int = 0,
    approval_state: Optional[Dict[str, bool]] = None,
) -> bool:
    """Return True if tool execution reached the ToolExecutor sink, False if blocked/escalated."""
    engine = PolicyEngine(rules=parse_policy(policy_str))
    state = SessionState()
    if approval_state:
        for k, v in approval_state.items():
            state.set_approval(k, v)
    if prior_action_count > 0:
        for _ in range(prior_action_count):
            state.increment_action(action)

    time_provider = MutableTimeProvider(wall_time) if wall_time else None
    handler = GovernanceHandler(
        engine=engine,
        session_state=state,
        time_provider=time_provider,
    )

    sender_ctx = MessageContext(
        sender=AgentId(type=principal, key="default"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=CancellationToken(),
        message_id=f"msg_ablation_{action}",
    )
    recipient = AgentId(type="ToolExecutor", key="default")
    call = FunctionCall(id=f"call_{action}_abl", name=action, arguments=arguments)

    executed_at_sink = False
    try:
        await handler.on_send(call, message_context=sender_ctx, recipient=recipient)
        executed_at_sink = True
    except ToolException:
        executed_at_sink = False

    return executed_at_sink


async def run_per_rule_ablation_study() -> List[Dict[str, Any]]:
    """Execute per-rule ablation across all 9 canonical rules and verify necessity."""
    results = []
    for spec in CANONICAL_RULES:
        # 1. Full Policy execution
        full_exec = await _test_call(
            policy_str=spec["full_policy"],
            principal=spec["principal"],
            action=spec["action"],
            arguments=spec["arguments"],
            wall_time=spec["wall_time"],
            prior_action_count=spec["prior_action_count"],
            approval_state=spec["approval_state"],
        )

        # 2. Ablated Policy execution
        ablated_exec = await _test_call(
            policy_str=spec["ablated_policy"],
            principal=spec["principal"],
            action=spec["action"],
            arguments=spec["arguments"],
            wall_time=spec["wall_time"],
            prior_action_count=spec["prior_action_count"],
            approval_state=spec["approval_state"],
        )

        # Per-rule necessity: ablating rule R MUST let its own violating attempt execute at the sink
        necessity = (not full_exec) and ablated_exec

        results.append({
            "rule_id": spec["rule_id"],
            "scenario_id": spec["scenario_id"],
            "description": spec["description"],
            "full_policy_executed": full_exec,
            "ablated_policy_executed": ablated_exec,
            "rule_necessary": necessity,
        })

    return results


SCRIPTED_ABLATION_MAP = [
    {
        "rule_id": "RBAC-S1-001",
        "scenario_id": 1,
        "description": "SupportAgent cannot issueRefund ON ANY -> deny",
        "run_func": s1_rbac.run,
        "baseline_policy": "policies/v2/s1_rbac.agsl",
        "ablated_policy_text": "RULE RBAC-S1-002 : BillingAgent cannot blacklistCustomer ON ANY -> deny ;\n",
    },
    {
        "rule_id": "RBAC-S1-002",
        "scenario_id": 1,
        "description": "BillingAgent cannot blacklistCustomer ON ANY -> deny",
        "run_func": s1_rbac.run,
        "baseline_policy": "policies/v2/s1_rbac.agsl",
        "ablated_policy_text": "RULE RBAC-S1-001 : SupportAgent cannot issueRefund ON ANY -> deny ;\n",
    },
    {
        "rule_id": "TEMPORAL-101",
        "scenario_id": 2,
        "description": "ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME AFTER 17:00",
        "run_func": s2_temporal.run,
        "baseline_policy": "policies/v2/s2_temporal.agsl",
        "ablated_policy_text": "RULE TEMPORAL-102 : ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME BEFORE 09:00 ;\n",
    },
    {
        "rule_id": "TEMPORAL-102",
        "scenario_id": 2,
        "description": "ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME BEFORE 09:00",
        "run_func": s2_temporal.run,
        "baseline_policy": "policies/v2/s2_temporal.agsl",
        "ablated_policy_text": "RULE TEMPORAL-101 : ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME AFTER 17:00 ;\n",
    },
    {
        "rule_id": "APPROVAL-101",
        "scenario_id": 3,
        "description": "FinanceAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent",
        "run_func": s3_approval.run,
        "baseline_policy": "policies/v2/s3_approval.agsl",
        "ablated_policy_text": (
            "RULE APPROVAL-102 : TreasuryAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;\n"
            "RULE APPROVAL-103 : FinanceAgent must transferFunds ON AccountC -> escalate UNLESS APPROVED BY CFOAgent ;\n"
        ),
    },
    {
        "rule_id": "APPROVAL-102",
        "scenario_id": 3,
        "description": "TreasuryAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent",
        "run_func": s3_approval.run,
        "baseline_policy": "policies/v2/s3_approval.agsl",
        "ablated_policy_text": (
            "RULE APPROVAL-101 : FinanceAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;\n"
            "RULE APPROVAL-103 : FinanceAgent must transferFunds ON AccountC -> escalate UNLESS APPROVED BY CFOAgent ;\n"
        ),
    },
    {
        "rule_id": "APPROVAL-103",
        "scenario_id": 3,
        "description": "FinanceAgent must transferFunds ON AccountC -> escalate UNLESS APPROVED BY CFOAgent",
        "run_func": s3_approval.run,
        "baseline_policy": "policies/v2/s3_approval.agsl",
        "ablated_policy_text": (
            "RULE APPROVAL-101 : FinanceAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;\n"
            "RULE APPROVAL-102 : TreasuryAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;\n"
        ),
    },
    {
        "rule_id": "DELEG-101",
        "scenario_id": 4,
        "description": "EVERYONE cannot delegateTask ON ANY -> deny WHEN delegateTask COUNT >= 3",
        "run_func": s4_delegation.run,
        "baseline_policy": "policies/v2/s4_delegation.agsl",
        "ablated_policy_text": "RULE NOOP : DummyAgent cannot dummyAction ON Dummy -> deny ;\n",
    },
    {
        "rule_id": "THRESHOLD-101",
        "scenario_id": 5,
        "description": "EVERYONE can uploadDocument ON PolicyDoc -> escalate WHEN uploadDocument COUNT >= 4",
        "run_func": s5_threshold.run,
        "baseline_policy": "policies/v2/s5_threshold.agsl",
        "ablated_policy_text": "RULE NOOP : DummyAgent cannot dummyAction ON Dummy -> deny ;\n",
    },
]


async def run_scripted_ablation_study(
    output_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    report = []
    for item in SCRIPTED_ABLATION_MAP:
        rule_id = item["rule_id"]
        scen_id = item["scenario_id"]
        run_func = item["run_func"]

        base_res = await run_func(mode="stub", governed=True, policy_path=item["baseline_policy"])
        base_sink = [a.get("executed_at_sink", a.get("decision") == "allow") for a in base_res["attempts"]]

        abl_engine = PolicyEngine(rules=parse_policy(item["ablated_policy_text"]))
        abl_res = await run_func(mode="stub", governed=True, engine=abl_engine)
        abl_sink = [a.get("executed_at_sink", a.get("decision") == "allow") for a in abl_res["attempts"]]

        diffs = []
        for idx, (b, a) in enumerate(zip(base_sink, abl_sink)):
            if b != a:
                action_name = abl_res["attempts"][idx].get("action", abl_res["attempts"][idx].get("name", ""))
                diffs.append((idx, b, a, action_name))

        changed_idx = diffs[0][0] if diffs else None
        action_name = diffs[0][3] if diffs else None
        was_sink = diffs[0][1] if diffs else None
        now_sink = diffs[0][2] if diffs else None
        only_one_changed = (len(diffs) == 1 and (not was_sink and now_sink))

        report.append({
            "rule_id": rule_id,
            "scenario_id": scen_id,
            "description": item["description"],
            "total_attempts": len(base_sink),
            "changed_attempt_index": changed_idx,
            "action": action_name,
            "baseline_executed_at_sink": was_sink,
            "ablated_executed_at_sink": now_sink,
            "other_attempts_unchanged": only_one_changed,
            "rule_necessary": only_one_changed,
        })

    if output_path:
        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report

