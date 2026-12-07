"""
Enforcement Layer for the Runtime Governance Engine.

This module executes policy decisions returned by the policy engine.
It is the single place where allow/deny/escalate outcomes are enforced,
separating enforcement concerns from interception (handler.py) and
evaluation (engine.py).

Responsibilities:
- ``handle_decision()``: Routes each PolicyDecision to the correct
  enforcement action (return message, raise ToolException, or escalate).
- ``notify_supervisor()``: Records escalations in the session state
  escalation queue and logs them for operator visibility.
- ``fail_close_decision()``: Creates a safe deny decision for error paths.

OWNERSHIP: Member 2 (Runtime Track).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional

from autogen_core import FunctionCall
from autogen_core.tool_agent import ToolException

from governance import state as _state_module
from governance.state import SessionState
from shared.config import (
    AUDIT_LOGGER_NAME,
    BLOCKED_PREFIX,
    ESCALATED_PREFIX,
    FAIL_CLOSE_MESSAGE,
)
from shared.exceptions import EnforcementError
from shared.models import PolicyDecision, PolicyQuery

logger = logging.getLogger(__name__)
audit_logger = logging.getLogger(AUDIT_LOGGER_NAME)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def handle_decision(
    decision: PolicyDecision,
    message: FunctionCall,
    *,
    query: Optional[PolicyQuery] = None,
    session_state: Optional[SessionState] = None,
) -> FunctionCall:
    """
    Enforce a policy decision on an intercepted FunctionCall.

    This is the **single enforcement point** in the governance pipeline.
    The GovernanceHandler in ``handler.py`` calls this after receiving a
    ``PolicyDecision`` from the policy engine.

    Parameters
    ----------
    decision:
        The policy engine's verdict (allow, deny, or escalate).
    message:
        The original ``FunctionCall`` being governed.
    query:
        Optional ``PolicyQuery`` used for escalation records.  Required
        only when ``decision.decision == 'escalate'``.
    session_state:
        Optional ``SessionState`` instance for state mutations.  Falls back
        to the module-level default from ``governance/state.py``.

    Returns
    -------
    FunctionCall
        The original message (unchanged) if the decision is ``allow``.

    Raises
    ------
    ToolException
        For ``deny`` or ``escalate`` decisions — provides feedback to the
        calling agent with the block/escalation reason.
    EnforcementError
        If the decision type is unrecognized (defensive coding).
    """
    ss: SessionState = (
        session_state if session_state is not None else _state_module._default
    )

    if decision.decision == 'allow':
        return _enforce_allow(message, ss)

    if decision.decision == 'deny':
        _enforce_deny(decision, message)

    if decision.decision == 'escalate':
        _enforce_escalate(decision, message, query=query, session_state=ss)

    # Unknown decision type — should never happen with validated PolicyDecision,
    # but defensive coding for safety
    raise EnforcementError(
        f"Unknown decision type: {decision.decision!r}. "
        f"Expected 'allow', 'deny', or 'escalate'."
    )


def notify_supervisor(
    query: PolicyQuery,
    decision: PolicyDecision,
    *,
    session_state: Optional[SessionState] = None,
) -> None:
    """
    Record an escalation for supervisor review.

    Appends an escalation entry to the session state's escalation queue
    and logs the escalation at WARNING level via the audit logger.

    In the MVP, this does NOT send real notifications (email, Slack, etc.).
    The escalation queue is readable by Member 3's benchmark scenarios
    via ``state.get_escalation_queue()``.

    Parameters
    ----------
    query:
        The ``PolicyQuery`` that triggered the escalation.
    decision:
        The ``PolicyDecision`` with the escalation reason and policy IDs.
    session_state:
        Optional ``SessionState`` instance.  Falls back to the module-level
        default from ``governance/state.py``.
    """
    ss: SessionState = (
        session_state if session_state is not None else _state_module._default
    )

    # Build escalation record
    entry = {
        'agent_id': query.agent_id,
        'action': query.action,
        'resource': query.resource,
        'policy_ids': list(decision.policy_ids),
        'message': decision.message,
        'timestamp': datetime.now(timezone.utc).isoformat(),
    }

    # Record in state
    ss.add_escalation(entry)

    # Log for operator visibility
    audit_logger.warning(
        "ESCALATION: agent=%s action=%s resource=%s policy_ids=%s reason=%s",
        query.agent_id,
        query.action,
        query.resource,
        decision.policy_ids,
        decision.message,
    )


def fail_close_decision() -> PolicyDecision:
    """
    Create a fail-close deny decision.

    Used by the GovernanceHandler when an unexpected exception occurs
    during context building or policy evaluation.  The deny decision
    uses the standard ``FAIL_CLOSE_MESSAGE`` from ``shared/config.py``.

    Returns
    -------
    PolicyDecision
        A deny decision with empty policy_ids and the fail-close message.
    """
    return PolicyDecision(
        decision='deny',
        policy_ids=[],
        message=FAIL_CLOSE_MESSAGE,
    )


# ---------------------------------------------------------------------------
# Private enforcement helpers
# ---------------------------------------------------------------------------


def _enforce_allow(message: FunctionCall, ss: SessionState) -> FunctionCall:
    """
    Enforce an allow decision: update session state and return the message.

    - Increments the action count for the function name.
    - If the action is a delegation (starts with 'delegate', case-insensitive),
      also increments the delegation depth.
    """
    ss.increment_action(message.name)

    if message.name.lower().startswith('delegate'):
        ss.increment_delegation()

    return message


def _enforce_deny(decision: PolicyDecision, message: FunctionCall) -> None:
    """
    Enforce a deny decision: raise ToolException with BLOCKED prefix.

    This function always raises — it never returns.
    """
    raise ToolException(
        call_id=message.id,
        content=f"{BLOCKED_PREFIX} {decision.message}",
        name=message.name,
    )


def _enforce_escalate(
    decision: PolicyDecision,
    message: FunctionCall,
    *,
    query: Optional[PolicyQuery] = None,
    session_state: Optional[SessionState] = None,
) -> None:
    """
    Enforce an escalate decision: notify supervisor, then raise ToolException.

    This function always raises — it never returns.
    """
    if query is not None:
        notify_supervisor(query, decision, session_state=session_state)

    raise ToolException(
        call_id=message.id,
        content=f"{ESCALATED_PREFIX} {decision.message} — pending approval",
        name=message.name,
    )
