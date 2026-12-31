"""
Thread-safe shared session state for the Runtime Governance Engine.

This module manages all mutable runtime state that persists across
multiple agent actions within a session:
- Action counts (for collective threshold rules)
- Approval state (for approval requirement rules)
- Delegation depth (for delegation chain rules)
- Escalation queue (for pending supervisor reviews)

OWNERSHIP: Member 2 (Runtime Track).
Member 1 reads state indirectly via GovernanceContext — never imports this
module directly. Member 3 calls reset_session_state() between scenarios and
uses getter functions in test assertions.

THREAD SAFETY: All state access is protected by a threading.Lock().
AutoGen's runtime may schedule agents on different threads for tool
execution. Without the lock, concurrent calls produce race conditions
and wrong counts. The concurrency unit test (test_state.py) verifies
this by running 2 threads × 1000 increments and asserting the final
count is exactly 2000.

ARCHITECTURE DECISION: We use a class-based design (SessionState) with a
module-level default instance. This provides:
- Testability: unit tests can create fresh instances with no shared state
- Spec compliance: module-level functions match the interface contract exactly
- Extensibility: future distributed scenarios could use multiple instances
"""

import copy
import threading
from typing import Any, Dict, List

from shared.exceptions import ValidationError


class SessionState:
    """
    Encapsulates all mutable governance session state with thread-safe
    accessors.

    All getters return copies (not references) to prevent callers from
    accidentally mutating the internal state without going through the
    lock-protected API.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._action_counts: Dict[str, int] = {}
        self._approval_state: Dict[str, bool] = {}
        self._delegation_depth: int = 0
        self._escalation_queue: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Action Counts — used by Collective Threshold rules
    # ------------------------------------------------------------------

    def increment_action(self, action_type: str) -> int:
        """
        Increment the count for an action type and return the new count.

        Called by the GovernanceHandler after an action is ALLOWED,
        so that subsequent threshold checks see the updated count.

        Raises:
            ValidationError: If action_type is empty or blank.
        """
        if not isinstance(action_type, str) or not action_type.strip():
            raise ValidationError(
                f"action_type must be a non-empty string, got {action_type!r}"
            )
        with self._lock:
            self._action_counts[action_type] = (
                self._action_counts.get(action_type, 0) + 1
            )
            return self._action_counts[action_type]

    def get_action_counts(self) -> Dict[str, int]:
        """Return a copy of all action counts (safe to mutate)."""
        with self._lock:
            return dict(self._action_counts)

    def get_action_count(self, action_type: str) -> int:
        """Return the count for a single action type (0 if not tracked)."""
        with self._lock:
            return self._action_counts.get(action_type, 0)

    # ------------------------------------------------------------------
    # Approval State — used by Approval Requirement rules
    # ------------------------------------------------------------------

    def set_approval(self, agent_id: str, approved: bool) -> None:
        """
        Record whether a specific agent has granted approval.

        Called by test fixtures and by the approval workflow to set
        preconditions before an action that requires approval.

        Raises:
            ValidationError: If agent_id is empty or blank.
        """
        if not isinstance(agent_id, str) or not agent_id.strip():
            raise ValidationError(
                f"agent_id must be a non-empty string, got {agent_id!r}"
            )
        with self._lock:
            self._approval_state[agent_id] = approved

    def get_approval_state(self) -> Dict[str, bool]:
        """Return a copy of the full approval state map (safe to mutate)."""
        with self._lock:
            return dict(self._approval_state)

    def is_approved(self, agent_id: str) -> bool:
        """Check if a specific agent has granted approval (False if unknown)."""
        with self._lock:
            return self._approval_state.get(agent_id, False)

    # ------------------------------------------------------------------
    # Delegation Depth — used by Delegation Chain rules
    # ------------------------------------------------------------------

    def increment_delegation(self) -> int:
        """
        Increment the delegation depth and return the new depth.

        Called by the GovernanceHandler when an allowed action is a
        delegation (e.g., delegateTask).
        """
        with self._lock:
            self._delegation_depth += 1
            return self._delegation_depth

    def get_delegation_depth(self) -> int:
        """Return the current delegation depth."""
        with self._lock:
            return self._delegation_depth

    # ------------------------------------------------------------------
    # Escalation Queue — used by Enforcement Layer for escalated actions
    # ------------------------------------------------------------------

    def add_escalation(self, entry: Dict[str, Any]) -> None:
        """
        Append an escalation record to the queue.

        Called by enforcement.py when a PolicyDecision is 'escalate'.
        Each entry typically contains: agent_id, action, resource,
        policy_ids, timestamp.
        """
        with self._lock:
            self._escalation_queue.append(entry)

    def get_escalation_queue(self) -> List[Dict[str, Any]]:
        """Return a deep copy of the escalation queue (safe to mutate)."""
        with self._lock:
            return copy.deepcopy(self._escalation_queue)

    def get_escalation_count(self) -> int:
        """Return the number of pending escalations."""
        with self._lock:
            return len(self._escalation_queue)

    # ------------------------------------------------------------------
    # Session Reset — called between benchmark scenario runs
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """
        Clear all session state.

        Called by Member 3 between benchmark scenario runs to ensure
        each scenario starts with a clean slate. Also useful in test
        fixtures (setUp / tearDown).
        """
        with self._lock:
            self._action_counts.clear()
            self._approval_state.clear()
            self._delegation_depth = 0
            self._escalation_queue.clear()


# ======================================================================
# Module-level default instance and convenience functions
# ======================================================================
# These match the interface contract from the work division document.
# All three members use these functions; only Member 2 modifies state.py.

_default = SessionState()


def increment_action(action_type: str) -> int:
    """Increment and return the action count (delegates to default session)."""
    return _default.increment_action(action_type)


def get_action_counts() -> Dict[str, int]:
    """Return a copy of all action counts."""
    return _default.get_action_counts()


def get_action_count(action_type: str) -> int:
    """Return count for a single action type."""
    return _default.get_action_count(action_type)


def set_approval(agent_id: str, approved: bool) -> None:
    """Record an agent's approval state."""
    _default.set_approval(agent_id, approved)


def get_approval_state() -> Dict[str, bool]:
    """Return a copy of the full approval state map."""
    return _default.get_approval_state()


def is_approved(agent_id: str) -> bool:
    """Check if a specific agent has granted approval."""
    return _default.is_approved(agent_id)


def increment_delegation() -> int:
    """Increment and return the delegation depth."""
    return _default.increment_delegation()


def get_delegation_depth() -> int:
    """Return the current delegation depth."""
    return _default.get_delegation_depth()


def add_escalation(entry: Dict[str, Any]) -> None:
    """Append an escalation record to the queue."""
    _default.add_escalation(entry)


def get_escalation_queue() -> List[Dict[str, Any]]:
    """Return a copy of the escalation queue."""
    return _default.get_escalation_queue()


def get_escalation_count() -> int:
    """Return the number of pending escalations."""
    return _default.get_escalation_count()


def reset_session_state() -> None:
    """Clear all session state (called between benchmark scenario runs)."""
    _default.reset()
