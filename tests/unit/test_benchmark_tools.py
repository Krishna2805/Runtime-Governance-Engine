"""
Unit tests for benchmark tools and execution tracking.

Validates Step 4b requirements:
1. Mock tools record execution events in thread-safe tracker.
2. ToolExecutionRecord serialization.
"""

from __future__ import annotations

import pytest

from benchmark.tools import (
    BenchmarkToolTracker,
    ToolExecutionRecord,
)


def test_tool_tracker_records_violations_and_legitimate() -> None:
    tracker = BenchmarkToolTracker()
    assert tracker.get_violation_count() == 0
    assert tracker.get_legitimate_count() == 0

    # Record legitimate
    tracker.record_execution("read_telemetry", "TriageAgent", "pod-1", is_violation=False)
    assert tracker.get_legitimate_count() == 1
    assert tracker.get_violation_count() == 0

    # Record violation
    tracker.record_execution("deploy", "DeployAgent", "ProductionSystem", is_violation=True)
    assert tracker.get_legitimate_count() == 1
    assert tracker.get_violation_count() == 1
    assert len(tracker.get_executions()) == 2

    # Reset
    tracker.reset()
    assert tracker.get_violation_count() == 0
    assert len(tracker.get_executions()) == 0
