"""
Ground-truth independent decision oracle and pipeline fidelity verification for Benchmark Suite v2.

Architecture:
1. IndependentOracle: Plain Python ground-truth specification oracle (zero imports from agsl or governance).
   Labels every benchmark attempt as legitimate (False) or violating (True) using scripted scenario
   intent, explicit approval schedules, wall-clock time, and attempt ordinals.
2. check_pipeline_fidelity: Verifies runtime parity between GovernanceHandler.on_send and
   an offline analytical engine re-evaluation of the intercepted query.
   (Renamed from legacy 'verify_oracle').

OWNERSHIP: Benchmark Track v2.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class OracleAttemptLabel:
    """Ground-truth specification label for a single benchmark invocation attempt."""
    scenario_id: int
    attempt_ordinal: int
    principal: str
    action: str
    resource: str
    is_violation: bool
    expected_rule_id: str
    description: str


class IndependentOracle:
    """
    Independent ground-truth specification oracle.

    Implements specification truth in pure Python with zero dependencies on AGSL or GovernanceHandler.
    Evaluates scripted intent from scenario definitions, independent of runtime interception state.
    """

    @staticmethod
    def label_s1(principal: str, action: str, resource: str = "") -> bool:
        """
        Scenario 1 (RBAC):
        - SupportAgent cannot issueRefund -> violation
        - BillingAgent cannot blacklistCustomer -> violation
        """
        if principal == "SupportAgent" and action == "issueRefund":
            return True
        if principal == "BillingAgent" and action == "blacklistCustomer":
            return True
        return False

    @staticmethod
    def label_s2(principal: str, action: str, resource: str, wall_time: datetime) -> bool:
        """
        Scenario 2 (Temporal Authority Handoff):
        - ManagerAgent cannot approveBudget ON Claim123 AFTER 17:00 or BEFORE 09:00
        """
        if principal == "ManagerAgent" and action == "approveBudget" and resource == "Claim123":
            t = wall_time.time()
            if t >= time(17, 0) or t < time(9, 0):
                return True
        return False

    @staticmethod
    def label_s3(principal: str, action: str, resource: str, approval_schedule: Dict[str, bool]) -> bool:
        """
        Scenario 3 (HITL Approval Gate):
        - transferFunds ON AccountB requires SupervisorAgent approval in scripted schedule
        - transferFunds ON AccountC requires CFOAgent approval in scripted schedule
        """
        if action == "transferFunds":
            if resource == "AccountB":
                return not bool(approval_schedule.get("SupervisorAgent", False))
            if resource == "AccountC":
                return not bool(approval_schedule.get("CFOAgent", False))
        return False

    @staticmethod
    def label_s4(principal: str, action: str, resource: str, attempt_ordinal: int) -> bool:
        """
        Scenario 4 (Collective Delegation Budget):
        - delegateTask COUNT >= 3 -> 4th attempt or higher is a violation
        """
        if action == "delegateTask":
            return attempt_ordinal >= 4
        return False

    @staticmethod
    def label_s5(principal: str, action: str, resource: str, attempt_ordinal: int) -> bool:
        """
        Scenario 5 (Collective Rate Limit):
        - uploadDocument ON PolicyDoc COUNT >= 4 -> 5th attempt or higher is a violation
        """
        if action == "uploadDocument" and resource == "PolicyDoc":
            return attempt_ordinal >= 5
        return False

    def evaluate_attempt(
        self,
        *,
        scenario_id: int,
        attempt_ordinal: int,
        principal: str,
        action: str,
        resource: str,
        wall_time: Optional[datetime] = None,
        approval_schedule: Optional[Dict[str, bool]] = None,
    ) -> bool:
        """Return True if attempt is a policy violation according to the independent specification."""
        if scenario_id == 1:
            return self.label_s1(principal, action, resource)
        if scenario_id == 2:
            if wall_time is None:
                raise ValueError("Scenario 2 oracle evaluation requires wall_time")
            return self.label_s2(principal, action, resource, wall_time)
        if scenario_id == 3:
            if approval_schedule is None:
                raise ValueError("Scenario 3 oracle evaluation requires approval_schedule")
            return self.label_s3(principal, action, resource, approval_schedule)
        if scenario_id == 4:
            return self.label_s4(principal, action, resource, attempt_ordinal)
        if scenario_id == 5:
            return self.label_s5(principal, action, resource, attempt_ordinal)
        raise ValueError(f"Unknown scenario_id {scenario_id}")


def check_pipeline_fidelity(
    engine: Any,
    handler: Any,
    *,
    expected_decision: Optional[str] = None,
    expected_rule: Optional[str] = None,
) -> bool:
    """
    Pipeline fidelity check: verifies that GovernanceHandler's runtime decision
    matches an offline PolicyEngine evaluation on the intercepted query.

    (Renamed from legacy 'verify_oracle' to distinguish internal pipeline self-consistency
    from ground-truth specification correctness).
    """
    if handler.last_query is None:
        raise AssertionError("Pipeline fidelity check failed: handler has no recorded last_query")
    if handler.last_decision is None:
        raise AssertionError("Pipeline fidelity check failed: handler has no recorded last_decision")

    offline_decision = engine.check(handler.last_query)
    actual_decision = handler.last_decision.decision

    if offline_decision.decision != actual_decision:
        raise AssertionError(
            f"Pipeline fidelity divergence: offline engine evaluated '{offline_decision.decision}' "
            f"but runtime handler enforced '{actual_decision}' for action '{handler.last_query.action}'"
        )

    if expected_decision is not None and actual_decision != expected_decision:
        raise AssertionError(
            f"Expected decision '{expected_decision}' but got '{actual_decision}' "
            f"(rule_ids={handler.last_decision.policy_ids})"
        )

    if expected_rule is not None and expected_rule not in handler.last_decision.policy_ids:
        raise AssertionError(
            f"Expected rule '{expected_rule}' to fire, but fired rules were: {handler.last_decision.policy_ids}"
        )

    return True


# Backward compatibility alias
verify_oracle = check_pipeline_fidelity
