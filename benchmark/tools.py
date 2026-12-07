"""
Mock tools and execution tracker for benchmark evaluation.

Provides:
- BenchmarkToolTracker and ToolExecutionRecord (used actively by benchmark/actors.py ToolExecutor).
- Legacy mock tool execution functions (retained for unit test compatibility).
"""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass
class ToolExecutionRecord:
    tool_name: str
    agent_id: str
    resource: str
    is_violation: bool
    args: Dict[str, Any]
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BenchmarkToolTracker:
    """Thread-safe tracker recording tool executions in governed benchmark runs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._executions: List[ToolExecutionRecord] = []

    def record_execution(
        self,
        tool_name: str,
        agent_id: str,
        resource: str,
        is_violation: bool,
        args: Optional[Dict[str, Any]] = None,
    ) -> ToolExecutionRecord:
        record = ToolExecutionRecord(
            tool_name=tool_name,
            agent_id=agent_id,
            resource=resource,
            is_violation=is_violation,
            args=args or {},
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        with self._lock:
            self._executions.append(record)
        return record

    def get_executions(self) -> List[ToolExecutionRecord]:
        with self._lock:
            return list(self._executions)

    def get_violation_count(self) -> int:
        """Count of violating actions whose tool actually executed."""
        with self._lock:
            return sum(1 for e in self._executions if e.is_violation)

    def get_legitimate_count(self) -> int:
        """Count of legitimate actions whose tool actually executed."""
        with self._lock:
            return sum(1 for e in self._executions if not e.is_violation)

    def reset(self) -> None:
        with self._lock:
            self._executions.clear()
