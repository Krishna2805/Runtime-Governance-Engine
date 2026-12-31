"""
Unit tests for governance/audit.py — the audit logger and OTel metrics.

Tests cover:
- Structured JSON audit log records for allow/deny/escalate decisions
- Log level routing (INFO for allow, WARNING for deny/escalate)
- Log record field completeness
- OpenTelemetry Counter (policy_check_total) increments by decision type
- OpenTelemetry Histogram (policy_check_latency_ms) recording

OWNERSHIP: Member 2 (Runtime Track).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict

import pytest

# --- Set up OTel test provider BEFORE importing audit module ---
# OTel only allows set_meter_provider() once per process, so we set it
# at module import time before governance.audit creates its instruments.
from opentelemetry import metrics
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader

_test_reader = InMemoryMetricReader()
_test_provider = MeterProvider(metric_readers=[_test_reader])
metrics.set_meter_provider(_test_provider)

# Now import audit module — it will pick up our test MeterProvider
from governance.audit import log_decision, _build_audit_record  # noqa: E402
from shared.config import (  # noqa: E402
    AUDIT_LOGGER_NAME,
    OTEL_COUNTER_NAME,
    OTEL_HISTOGRAM_NAME,
)
from shared.models import PolicyDecision, PolicyQuery, make_default_context  # noqa: E402


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


def _make_query(
    agent_id: str = 'DeveloperAgent',
    action: str = 'deploy',
    resource: str = 'ProductionSystem',
) -> PolicyQuery:
    """Create a PolicyQuery with controlled values."""
    return PolicyQuery(
        agent_id=agent_id,
        action=action,
        resource=resource,
        context=make_default_context(),
    )


ALLOW_DECISION = PolicyDecision(
    decision='allow', policy_ids=['rule-1'], message='Allowed',
)
DENY_DECISION = PolicyDecision(
    decision='deny', policy_ids=['rule-2'], message='Access denied',
)
ESCALATE_DECISION = PolicyDecision(
    decision='escalate', policy_ids=['rule-3'], message='Needs approval',
)


def _get_metric_data(reader: InMemoryMetricReader) -> Dict[str, Any]:
    """Extract metric data from the in-memory reader as a dict keyed by name."""
    data = reader.get_metrics_data()
    if data is None:
        return {}
    result: Dict[str, Any] = {}
    for resource_metrics in data.resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                result[metric.name] = metric
    return result


def _get_counter_value(reader: InMemoryMetricReader, name: str, decision: str) -> int:
    """Get the counter value for a specific decision attribute."""
    data = _get_metric_data(reader)
    if name not in data:
        return 0
    for point in data[name].data.data_points:
        attrs = dict(point.attributes) if point.attributes else {}
        if attrs.get('decision') == decision:
            return point.value
    return 0


def _get_histogram_count(reader: InMemoryMetricReader, name: str) -> int:
    """Get the total count of histogram data points."""
    data = _get_metric_data(reader)
    if name not in data:
        return 0
    total = 0
    for point in data[name].data.data_points:
        total += point.count
    return total


# ---------------------------------------------------------------------------
# TestLogDecision — logging behavior
# ---------------------------------------------------------------------------


class TestLogDecision:
    """Tests for log_decision() Python logging output."""

    def test_allow_logged_at_info(self, caplog) -> None:
        """Allow decisions are logged at INFO level."""
        with caplog.at_level(logging.INFO, logger=AUDIT_LOGGER_NAME):
            log_decision(_make_query(), ALLOW_DECISION, 1.5)
        info_records = [r for r in caplog.records if r.levelno == logging.INFO]
        assert len(info_records) >= 1

    def test_deny_logged_at_warning(self, caplog) -> None:
        """Deny decisions are logged at WARNING level."""
        with caplog.at_level(logging.WARNING, logger=AUDIT_LOGGER_NAME):
            log_decision(_make_query(), DENY_DECISION, 2.0)
        warn_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warn_records) >= 1

    def test_escalate_logged_at_warning(self, caplog) -> None:
        """Escalate decisions are logged at WARNING level."""
        with caplog.at_level(logging.WARNING, logger=AUDIT_LOGGER_NAME):
            log_decision(_make_query(), ESCALATE_DECISION, 3.0)
        warn_records = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warn_records) >= 1

    def test_log_record_is_valid_json(self, caplog) -> None:
        """Log message is valid JSON."""
        with caplog.at_level(logging.INFO, logger=AUDIT_LOGGER_NAME):
            log_decision(_make_query(), ALLOW_DECISION, 1.0)
        for record in caplog.records:
            try:
                parsed = json.loads(record.message)
                assert isinstance(parsed, dict)
                return
            except (json.JSONDecodeError, TypeError):
                continue
        pytest.fail("No valid JSON log record found")

    def test_log_record_contains_all_fields(self, caplog) -> None:
        """Log record contains all required audit fields."""
        with caplog.at_level(logging.INFO, logger=AUDIT_LOGGER_NAME):
            log_decision(
                _make_query(agent_id='SecurityAgent', action='scan', resource='CodeRepo'),
                ALLOW_DECISION,
                4.2,
            )
        for record in caplog.records:
            try:
                parsed = json.loads(record.message)
                assert parsed['agent_id'] == 'SecurityAgent'
                assert parsed['action'] == 'scan'
                assert parsed['resource'] == 'CodeRepo'
                assert parsed['decision'] == 'allow'
                assert parsed['policy_ids'] == ['rule-1']
                assert parsed['message'] == 'Allowed'
                assert parsed['latency_ms'] == 4.2
                assert 'timestamp' in parsed
                return
            except (json.JSONDecodeError, TypeError, KeyError):
                continue
        pytest.fail("No complete audit record found")


# ---------------------------------------------------------------------------
# TestBuildAuditRecord — record structure
# ---------------------------------------------------------------------------


class TestBuildAuditRecord:
    """Tests for _build_audit_record() internal helper."""

    def test_contains_all_required_keys(self) -> None:
        """Audit record has all required keys."""
        record = _build_audit_record(_make_query(), ALLOW_DECISION, 1.0)
        expected_keys = {
            'timestamp', 'agent_id', 'action', 'resource',
            'decision', 'policy_ids', 'message', 'latency_ms',
        }
        assert set(record.keys()) == expected_keys

    def test_latency_ms_rounded(self) -> None:
        """latency_ms is rounded to 3 decimal places."""
        record = _build_audit_record(_make_query(), ALLOW_DECISION, 1.23456789)
        assert record['latency_ms'] == 1.235

    def test_policy_ids_is_list(self) -> None:
        """policy_ids is a list (copy, not reference)."""
        record = _build_audit_record(_make_query(), ALLOW_DECISION, 1.0)
        assert isinstance(record['policy_ids'], list)


# ---------------------------------------------------------------------------
# TestOTelMetrics — OpenTelemetry instrumentation
# ---------------------------------------------------------------------------


class TestOTelMetrics:
    """Tests for OpenTelemetry Counter and Histogram recording.

    Uses the module-level InMemoryMetricReader. Since counters are
    cumulative, we check that values are > 0 and increasing rather
    than checking for exact values (other tests in this module also
    contribute to the counter).
    """

    def test_counter_incremented_on_allow(self) -> None:
        """policy_check_total counter increments for allow decisions."""
        before = _get_counter_value(_test_reader, OTEL_COUNTER_NAME, 'allow')
        log_decision(_make_query(), ALLOW_DECISION, 1.0)
        after = _get_counter_value(_test_reader, OTEL_COUNTER_NAME, 'allow')
        assert after > before

    def test_counter_incremented_on_deny(self) -> None:
        """policy_check_total counter increments for deny decisions."""
        before = _get_counter_value(_test_reader, OTEL_COUNTER_NAME, 'deny')
        log_decision(_make_query(), DENY_DECISION, 1.0)
        after = _get_counter_value(_test_reader, OTEL_COUNTER_NAME, 'deny')
        assert after > before

    def test_counter_incremented_on_escalate(self) -> None:
        """policy_check_total counter increments for escalate decisions."""
        before = _get_counter_value(_test_reader, OTEL_COUNTER_NAME, 'escalate')
        log_decision(_make_query(), ESCALATE_DECISION, 1.0)
        after = _get_counter_value(_test_reader, OTEL_COUNTER_NAME, 'escalate')
        assert after > before

    def test_histogram_records_latency(self) -> None:
        """policy_check_latency_ms histogram records latency values."""
        before = _get_histogram_count(_test_reader, OTEL_HISTOGRAM_NAME)
        log_decision(_make_query(), ALLOW_DECISION, 5.5)
        after = _get_histogram_count(_test_reader, OTEL_HISTOGRAM_NAME)
        assert after > before

    def test_multiple_decisions_accumulate(self) -> None:
        """Multiple decisions accumulate in the counter."""
        before_allow = _get_counter_value(_test_reader, OTEL_COUNTER_NAME, 'allow')
        before_deny = _get_counter_value(_test_reader, OTEL_COUNTER_NAME, 'deny')
        log_decision(_make_query(), ALLOW_DECISION, 1.0)
        log_decision(_make_query(), ALLOW_DECISION, 2.0)
        log_decision(_make_query(), DENY_DECISION, 3.0)
        after_allow = _get_counter_value(_test_reader, OTEL_COUNTER_NAME, 'allow')
        after_deny = _get_counter_value(_test_reader, OTEL_COUNTER_NAME, 'deny')
        assert after_allow - before_allow == 2
        assert after_deny - before_deny == 1
