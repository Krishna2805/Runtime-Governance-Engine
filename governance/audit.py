"""
Audit Logger and OpenTelemetry Metrics for the Runtime Governance Engine.

This module provides structured JSON audit logging and OpenTelemetry
instrumentation for every policy decision.  It is called by the
GovernanceHandler after each decision (allow, deny, escalate, or
fail-close).

Two observability channels:
1. **Python ``logging``**: Structured JSON records via the audit logger
   (``rge.audit``).  Allow decisions are logged at INFO; deny and
   escalate at WARNING.
2. **OpenTelemetry**: Counter (``policy_check_total``) for decision
   tallies and Histogram (``policy_check_latency_ms``) for latency
   distribution.

OWNERSHIP: Member 2 (Runtime Track).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict

from opentelemetry import metrics

from shared.config import (
    AUDIT_LOGGER_NAME,
    OTEL_COUNTER_NAME,
    OTEL_HISTOGRAM_NAME,
    OTEL_SERVICE_NAME,
)
from shared.models import PolicyDecision, PolicyQuery

audit_logger = logging.getLogger(AUDIT_LOGGER_NAME)


# ---------------------------------------------------------------------------
# OpenTelemetry Meter & Instruments (lazy-initialized module-level)
# ---------------------------------------------------------------------------

_meter: metrics.Meter = metrics.get_meter(OTEL_SERVICE_NAME)

_decision_counter: metrics.Counter = _meter.create_counter(
    name=OTEL_COUNTER_NAME,
    description="Total number of policy decisions by type",
    unit="1",
)

_latency_histogram: metrics.Histogram = _meter.create_histogram(
    name=OTEL_HISTOGRAM_NAME,
    description="Policy check latency in milliseconds",
    unit="ms",
)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def log_decision(
    query: PolicyQuery,
    decision: PolicyDecision,
    latency_ms: float,
) -> None:
    """
    Log a governance decision and record OpenTelemetry metrics.

    This is the **single audit point** in the governance pipeline.
    The GovernanceHandler calls this after every policy evaluation,
    regardless of the outcome.

    Parameters
    ----------
    query:
        The ``PolicyQuery`` that was evaluated (agent_id, action, resource).
    decision:
        The ``PolicyDecision`` returned by the engine (or fail-close).
    latency_ms:
        Time in milliseconds from the start of interception to the
        decision.  Excludes ToolException overhead.

    Side Effects
    ------------
    - Logs a structured JSON record to the ``rge.audit`` logger.
    - Increments the ``policy_check_total`` OTel Counter.
    - Records ``latency_ms`` in the ``policy_check_latency_ms`` OTel Histogram.
    """
    # --- Build structured record ---
    record = _build_audit_record(query, decision, latency_ms)
    record_json = json.dumps(record)

    # --- Log via Python logging ---
    if decision.decision == 'allow':
        audit_logger.info(record_json)
    else:
        # deny and escalate are higher severity — visible in default configs
        audit_logger.warning(record_json)

    # --- Record OpenTelemetry metrics ---
    _decision_counter.add(1, attributes={"decision": decision.decision})
    _latency_histogram.record(latency_ms, attributes={"decision": decision.decision})


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _build_audit_record(
    query: PolicyQuery,
    decision: PolicyDecision,
    latency_ms: float,
) -> Dict[str, Any]:
    """
    Build a structured audit record dict.

    The record contains all governance-relevant fields for post-hoc
    analysis, compliance reporting, and forensic investigation.
    """
    return {
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'agent_id': query.agent_id,
        'action': query.action,
        'resource': query.resource,
        'decision': decision.decision,
        'policy_ids': list(decision.policy_ids),
        'message': decision.message,
        'latency_ms': round(latency_ms, 3),
    }
