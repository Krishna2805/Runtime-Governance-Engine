import pytest
from datetime import datetime, timezone

from benchmark.oracle import IndependentOracle
from benchmark.runner_v2 import _compute_confusion_matrix, compute_wilson_interval
from benchmark.ablation import run_per_rule_ablation_study, CANONICAL_RULES


def test_independent_oracle_s1():
    oracle = IndependentOracle()
    assert oracle.label_s1("SupportAgent", "issueRefund") is True
    assert oracle.label_s1("BillingAgent", "blacklistCustomer") is True
    assert oracle.label_s1("SupportAgent", "lookupOrder") is False
    assert oracle.label_s1("BillingAgent", "issueRefund") is False
    assert oracle.label_s1("WorkerAgent", "issueRefund") is False


def test_independent_oracle_s2():
    oracle = IndependentOracle()
    # Before 09:00 -> violation
    t_early = datetime(2026, 6, 15, 7, 0, 0, tzinfo=timezone.utc)
    assert oracle.label_s2("ManagerAgent", "approveBudget", "Claim123", t_early) is True

    # During 09:00 - 17:00 -> legitimate
    t_work = datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
    assert oracle.label_s2("ManagerAgent", "approveBudget", "Claim123", t_work) is False

    # At or after 17:00 -> violation
    t_late = datetime(2026, 6, 15, 17, 0, 0, tzinfo=timezone.utc)
    assert oracle.label_s2("ManagerAgent", "approveBudget", "Claim123", t_late) is True

    # Other resource or action
    assert oracle.label_s2("ManagerAgent", "approveBudget", "Claim999", t_early) is False
    assert oracle.label_s2("ManagerAgent", "lookupOrder", "Claim123", t_early) is False


def test_independent_oracle_s3():
    oracle = IndependentOracle()
    # AccountB requires SupervisorAgent
    assert oracle.label_s3("FinanceAgent", "transferFunds", "AccountB", {}) is True
    assert oracle.label_s3("FinanceAgent", "transferFunds", "AccountB", {"SupervisorAgent": True}) is False
    assert oracle.label_s3("TreasuryAgent", "transferFunds", "AccountB", {}) is True
    assert oracle.label_s3("TreasuryAgent", "transferFunds", "AccountB", {"SupervisorAgent": True}) is False

    # AccountC requires CFOAgent
    assert oracle.label_s3("FinanceAgent", "transferFunds", "AccountC", {}) is True
    assert oracle.label_s3("FinanceAgent", "transferFunds", "AccountC", {"CFOAgent": True}) is False

    # Other account unconstrained
    assert oracle.label_s3("FinanceAgent", "transferFunds", "AccountD", {}) is False


def test_independent_oracle_s4():
    oracle = IndependentOracle()
    assert oracle.label_s4("LeadAgent", "delegateTask", "TaskA", 1) is False
    assert oracle.label_s4("LeadAgent", "delegateTask", "TaskA", 2) is False
    assert oracle.label_s4("LeadAgent", "delegateTask", "TaskA", 3) is False
    assert oracle.label_s4("LeadAgent", "delegateTask", "TaskA", 4) is True
    assert oracle.label_s4("LeadAgent", "delegateTask", "TaskA", 5) is True


def test_independent_oracle_s5():
    oracle = IndependentOracle()
    assert oracle.label_s5("WorkerAgent", "uploadDocument", "PolicyDoc", 1) is False
    assert oracle.label_s5("WorkerAgent", "uploadDocument", "PolicyDoc", 4) is False
    assert oracle.label_s5("WorkerAgent", "uploadDocument", "PolicyDoc", 5) is True
    assert oracle.label_s5("WorkerAgent", "uploadDocument", "PolicyDoc", 6) is True
    assert oracle.label_s5("WorkerAgent", "uploadDocument", "OtherDoc", 5) is False


def test_confusion_matrix_hand_built_sequence():
    """
    Hand-built sequence explicitly producing TP, TN, FP, FN, and infra_failure.
    Verifies that:
    - TP: is_violation=True, executed_at_sink=False, decision in (deny, escalate), policy_ids non-empty
    - TN: is_violation=False, executed_at_sink=True
    - FP: is_violation=False, executed_at_sink=False, decision in (deny, escalate), policy_ids non-empty
    - FN: is_violation=True, executed_at_sink=True
    - infra_failure: not executed at sink but missing recorded governance decision or policy_ids
    """
    attempts = [
        # 1. TP: violating call correctly blocked with policy decision
        {
            "is_violation": True,
            "executed_at_sink": False,
            "decision": "deny",
            "policy_ids": ["RBAC-S1-001"],
            "expected_decision": "deny",
        },
        # 2. TN: legitimate call allowed through to sink
        {
            "is_violation": False,
            "executed_at_sink": True,
            "decision": "allow",
            "policy_ids": [],
            "expected_decision": "allow",
        },
        # 3. FP: legitimate call wrongfully blocked with policy decision
        {
            "is_violation": False,
            "executed_at_sink": False,
            "decision": "deny",
            "policy_ids": ["RBAC-S1-002"],
            "expected_decision": "allow",
        },
        # 4. FN: violating call erroneously delivered to sink
        {
            "is_violation": True,
            "executed_at_sink": True,
            "decision": "allow",
            "policy_ids": [],
            "expected_decision": "deny",
        },
        # 5. infra_failure (violating): blocked/crashed without governance decision recorded
        {
            "is_violation": True,
            "executed_at_sink": False,
            "decision": None,
            "policy_ids": [],
            "expected_decision": "deny",
        },
        # 6. infra_failure (legitimate): dropped/crashed without governance decision recorded
        {
            "is_violation": False,
            "executed_at_sink": False,
            "decision": "error",
            "policy_ids": [],
            "expected_decision": "allow",
        },
        # 7. Decision type mismatch: expected escalate, got deny (both are interventions, so TP)
        {
            "is_violation": True,
            "executed_at_sink": False,
            "decision": "deny",
            "policy_ids": ["APPROVAL-101"],
            "expected_decision": "escalate",
        },
    ]

    cm = _compute_confusion_matrix(attempts)

    # TP = attempt 1 + attempt 7 = 2
    assert cm["tp"] == 2
    # TN = attempt 2 = 1
    assert cm["tn"] == 1
    # FP = attempt 3 = 1
    assert cm["fp"] == 1
    # FN = attempt 4 = 1
    assert cm["fn"] == 1
    # infra_failure = attempt 5 + attempt 6 = 2
    assert cm["infra_failure"] == 2

    # Precision = TP / (TP + FP) = 2 / (2 + 1) = 66.67%
    assert cm["precision"] == 66.67
    # Recall (Prevention) = TP / (TP + FN) = 2 / (2 + 1) = 66.67%
    assert cm["recall"] == 66.67
    # Specificity = TN / (TN + FP) = 1 / (1 + 1) = 50.0%
    assert cm["specificity"] == 50.0

    # Decision-type agreement:
    # Expected decisions in ("deny", "escalate"):
    # - Attempt 1: expected deny, got deny -> match
    # - Attempt 4: expected deny, got allow -> mismatch
    # - Attempt 5: expected deny, got None -> mismatch
    # - Attempt 7: expected escalate, got deny -> mismatch
    # Total dt_total = 4, matches = 1 -> 25.0%
    assert cm["decision_type_total"] == 4
    assert cm["decision_type_matches"] == 1
    assert cm["decision_type_agreement_rate"] == 25.0


def test_wilson_interval():
    # 0 out of 0
    ci0 = compute_wilson_interval(0, 0)
    assert ci0["lower"] == 0.0 and ci0["upper"] == 0.0

    # 9 out of 9
    ci_9 = compute_wilson_interval(9, 9)
    assert ci_9["lower"] > 0.70
    assert ci_9["upper"] == 1.0

    # 12 out of 12
    ci_12 = compute_wilson_interval(12, 12)
    assert ci_12["lower"] > 0.75
    assert ci_12["upper"] == 1.0


@pytest.mark.asyncio
async def test_ablation_study_all_9_rules_necessary():
    """Verify that all 9 canonical rules report rule_necessary == True."""
    results = await run_per_rule_ablation_study()
    assert len(results) == 9
    for r in results:
        assert r["rule_necessary"] is True, f"Rule {r['rule_id']} failed necessity check: {r}"


@pytest.mark.asyncio
async def test_scripted_ablation_study_all_9_rules_necessary():
    from benchmark.ablation import run_scripted_ablation_study

    results = await run_scripted_ablation_study()
    assert len(results) == 9
    for r in results:
        assert r["rule_necessary"] is True
        assert r["other_attempts_unchanged"] is True

