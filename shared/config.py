"""
Shared configuration constants for the Runtime Governance Engine (RGE).

This module defines context key names, default values, metric names,
and runtime configuration parameters used across all three tracks.

Using named constants instead of bare strings prevents typos that would
cause silent bugs (e.g., Member 1's engine reading 'risk_Score' while
Member 2's context builder writes 'risk_score').

OWNERSHIP: This file is owned by ALL team members.
Any change requires consensus from all three members before merging.
"""

# ---------------------------------------------------------------------------
# Context Key Names
# ---------------------------------------------------------------------------
# These constants correspond to the keys in GovernanceContext (TypedDict).
# Member 2 uses them when building the context in governance/context.py.
# Member 1 uses them when reading the context in the PolicyEngine.
# Member 3 uses them when setting up test fixtures.

CTX_TIMESTAMP = 'timestamp'
CTX_RISK_SCORE = 'risk_score'
CTX_APPROVAL_STATE = 'approval_state'
CTX_DELEGATION_DEPTH = 'delegation_depth'
CTX_ACTION_COUNTS = 'action_counts'
CTX_EXTRA = 'extra'


# ---------------------------------------------------------------------------
# Default Values
# ---------------------------------------------------------------------------

DEFAULT_RISK_SCORE: float = 0.0
MAX_RISK_SCORE: float = 100.0


# ---------------------------------------------------------------------------
# Policy Store Configuration
# ---------------------------------------------------------------------------

DEFAULT_POLICY_PATH: str = 'policies/policies.agsl'
POLICY_RELOAD_INTERVAL_SEC: int = 5


# ---------------------------------------------------------------------------
# Enforcement Messages
# ---------------------------------------------------------------------------

FAIL_CLOSE_MESSAGE: str = 'Governance engine error — fail close'
BLOCKED_PREFIX: str = '[BLOCKED]'
ESCALATED_PREFIX: str = '[ESCALATED]'


# ---------------------------------------------------------------------------
# Audit Logging
# ---------------------------------------------------------------------------

AUDIT_LOGGER_NAME: str = 'rge.audit'


# ---------------------------------------------------------------------------
# OpenTelemetry Metric Names
# ---------------------------------------------------------------------------

OTEL_SERVICE_NAME: str = 'runtime-governance-engine'
OTEL_COUNTER_NAME: str = 'policy_check_total'
OTEL_HISTOGRAM_NAME: str = 'policy_check_latency_ms'

