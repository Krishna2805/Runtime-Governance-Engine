"""
Shared data models for the Runtime Governance Engine (RGE).

This module defines the core data structures that cross all component boundaries:
- GovernanceContext: Runtime state attached to every policy query
- PolicyQuery: The request sent from the interceptor to the policy engine
- PolicyDecision: The response returned from the policy engine
- PolicyEngineProtocol: Interface contract for the policy engine

OWNERSHIP: This file is owned by ALL team members.
Any change requires consensus from all three members before merging.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Protocol, TypedDict

from shared.exceptions import ValidationError


# ---------------------------------------------------------------------------
# Module-level constants for runtime validation
# ---------------------------------------------------------------------------

_VALID_DECISIONS = frozenset({'allow', 'deny', 'escalate'})

_GOVERNANCE_CONTEXT_KEYS = frozenset({
    'timestamp', 'risk_score', 'approval_state',
    'delegation_depth', 'action_counts', 'extra',
})


# ---------------------------------------------------------------------------
# GovernanceContext — the runtime state bag attached to every PolicyQuery
# ---------------------------------------------------------------------------

class GovernanceContext(TypedDict):
    """
    Runtime context attached to every PolicyQuery.

    Member 2 (Runtime Track) populates this via governance/context.py.
    Member 1 (Language Track) reads it inside PolicyEngine.check().
    Member 3 (Research Track) manipulates it in test fixtures.

    All key name changes require agreement from all three members.
    Corresponding string constants live in shared/config.py.
    """
    timestamp: datetime                # Wall-clock time of the action (UTC)
    risk_score: float                  # 0.0–100.0, default 0.0 if unknown
    approval_state: Dict[str, bool]    # {approver_agent_id: True/False}
    delegation_depth: int              # Number of delegation hops so far
    action_counts: Dict[str, int]      # {action_type: count_this_session}
    extra: Dict[str, Any]             # Anything scenario-specific


def make_default_context(**overrides: Any) -> GovernanceContext:
    """
    Create a GovernanceContext with sensible defaults.

    Used by all three members for testing and bootstrapping.
    Any field can be overridden via keyword arguments.

    Validates:
        - Override keys must be valid GovernanceContext fields.
        - risk_score is clamped to [0.0, 100.0].

    Raises:
        ValidationError: If an unknown key is passed.

    Example:
        ctx = make_default_context(risk_score=85.0, delegation_depth=2)
    """
    # Validate override keys
    unknown_keys = set(overrides.keys()) - _GOVERNANCE_CONTEXT_KEYS
    if unknown_keys:
        raise ValidationError(
            f"Unknown GovernanceContext keys: {unknown_keys}. "
            f"Valid keys: {sorted(_GOVERNANCE_CONTEXT_KEYS)}"
        )

    # Clamp risk_score to valid range
    if 'risk_score' in overrides:
        score = float(overrides['risk_score'])
        overrides['risk_score'] = max(0.0, min(100.0, score))

    ctx: GovernanceContext = {
        'timestamp': datetime.now(timezone.utc),
        'risk_score': 0.0,
        'approval_state': {},
        'delegation_depth': 0,
        'action_counts': {},
        'extra': {},
    }
    ctx.update(overrides)  # type: ignore[typeddict-item]
    return ctx


# ---------------------------------------------------------------------------
# PolicyQuery — sent from the Governance Interceptor to the Policy Engine
# ---------------------------------------------------------------------------

@dataclass
class PolicyQuery:
    """
    Query sent from the Governance Interceptor (Member 2) to the
    Policy Engine (Member 1).

    Contains the agent identity, the action being attempted, the target
    resource, and the full governance context at the time of interception.

    Raises:
        ValidationError: If agent_id, action, or resource is empty/blank.
    """
    agent_id: str
    action: str
    resource: str
    context: GovernanceContext

    def __post_init__(self) -> None:
        if not isinstance(self.agent_id, str) or not self.agent_id.strip():
            raise ValidationError(
                "PolicyQuery.agent_id must be a non-empty string, "
                f"got {self.agent_id!r}"
            )
        if not isinstance(self.action, str) or not self.action.strip():
            raise ValidationError(
                "PolicyQuery.action must be a non-empty string, "
                f"got {self.action!r}"
            )
        if not isinstance(self.resource, str) or not self.resource.strip():
            raise ValidationError(
                "PolicyQuery.resource must be a non-empty string, "
                f"got {self.resource!r}"
            )


# ---------------------------------------------------------------------------
# PolicyDecision — returned from the Policy Engine to the Enforcement Layer
# ---------------------------------------------------------------------------

@dataclass
class PolicyDecision:
    """
    Decision returned from the Policy Engine (Member 1) to the
    Enforcement Layer (Member 2).

    Contains the enforcement action, which policy rule IDs fired, and a
    human-readable explanation suitable for the audit log.

    Raises:
        ValidationError: If decision is not 'allow', 'deny', or 'escalate'.
    """
    decision: Literal['allow', 'deny', 'escalate']
    policy_ids: List[str] = field(default_factory=list)
    message: str = ''

    def __post_init__(self) -> None:
        if self.decision not in _VALID_DECISIONS:
            raise ValidationError(
                f"PolicyDecision.decision must be one of "
                f"{sorted(_VALID_DECISIONS)}, got {self.decision!r}"
            )


# ---------------------------------------------------------------------------
# PolicyEngineProtocol — interface contract for dependency injection
# ---------------------------------------------------------------------------

class PolicyEngineProtocol(Protocol):
    """
    Protocol defining the interface that any PolicyEngine must satisfy.

    Member 1 implements the real PolicyEngine in agsl/engine.py.
    Member 2 codes against this protocol so that mock/stub engines can
    be injected during development and testing without depending on
    the real Lark parser or AGSL grammar.

    Usage in Member 2's GovernanceHandler:
        def __init__(self, engine: PolicyEngineProtocol): ...
    """

    def check(self, query: PolicyQuery) -> PolicyDecision:
        """Evaluate a PolicyQuery against loaded rules and return a decision."""
        ...

    def reload(self, rules: list) -> None:
        """Replace the active ruleset atomically (for hot-reload)."""
        ...
