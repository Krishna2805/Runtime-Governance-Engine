"""
Time provider abstraction for deterministic benchmark execution.

Production code can use the real TimeProvider (returns datetime.now(UTC)),
while benchmarks inject a MockTimeProvider with a fixed timestamp so that
temporal governance rules are evaluated deterministically.

OWNERSHIP: Member 3 (Research Track).
"""

from __future__ import annotations

from datetime import datetime, timezone


class TimeProvider:
    """Base time provider — returns the current UTC wall-clock time."""

    def get_now(self) -> datetime:
        """Return the current UTC datetime."""
        return datetime.now(timezone.utc)


class MockTimeProvider(TimeProvider):
    """Test double that always returns a predetermined timestamp.

    Parameters
    ----------
    fixed_time:
        The datetime value that :meth:`get_now` will return on every call.
    """

    def __init__(self, fixed_time: datetime) -> None:
        self._fixed_time = fixed_time

    def get_now(self) -> datetime:
        """Return the pre-configured fixed timestamp."""
        return self._fixed_time


class MutableTimeProvider(TimeProvider):
    """Time provider whose timestamp can be mutated across scenario legs."""

    def __init__(self, current_time: datetime) -> None:
        self._current_time = current_time

    def set_time(self, new_time: datetime) -> None:
        """Update the returned timestamp."""
        self._current_time = new_time

    def get_now(self) -> datetime:
        """Return the currently set timestamp."""
        return self._current_time

