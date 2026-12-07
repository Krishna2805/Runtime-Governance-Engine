"""
Unit tests for governance/store.py — PolicyStore and load_policy_file.

Tests use Pytest's ``tmp_path`` fixture for file isolation — the
canonical ``policies/policies.yaml`` is never mutated.

Test helpers:
- StubRule: minimal opaque rule object (PolicyStore never inspects fields)
- _stub_parser: converts YAML text → list of StubRule instances
- MockEngine: records ``reload()`` calls for assertion
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, List
from unittest.mock import MagicMock

import pytest
import yaml

from governance.store import PolicyStore, load_policy_file
from shared.exceptions import PolicyLoadError


# ======================================================================
# Test helpers — defined once, used across all test classes
# ======================================================================

@dataclass
class StubRule:
    """Minimal opaque rule object for testing."""
    id: str
    name: str


def _stub_parser(text: str) -> List[Any]:
    """Parse YAML text into a list of StubRule objects."""
    data = yaml.safe_load(text)
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of rules, got {type(data).__name__}")
    return [StubRule(id=r['id'], name=r.get('name', '')) for r in data]


def _write_policy_file(path, rules: list[dict]) -> None:
    """Helper: write a list of rule dicts as YAML to a file."""
    path.write_text(yaml.dump(rules, default_flow_style=False), encoding='utf-8')


class MockEngine:
    """
    Mock PolicyEngineProtocol for testing.

    Records every ``reload()`` call so tests can assert:
    - How many times reload was called (``reload_count``)
    - What rules were last loaded (``rules``)
    - Full history of all reload calls (``reload_history``)
    """

    def __init__(self) -> None:
        self.rules: list = []
        self.reload_count: int = 0
        self.reload_history: list[list] = []

    def check(self, query: Any) -> Any:
        """Stub — not exercised in store tests."""
        ...

    def reload(self, rules: list) -> None:
        """Record the reload call."""
        self.rules = rules
        self.reload_count += 1
        self.reload_history.append(rules)


# ======================================================================
# Sample YAML content for test files
# ======================================================================

_SAMPLE_RULES_YAML = [
    {'id': 'RULE-001', 'name': 'Allow deploy'},
    {'id': 'RULE-002', 'name': 'Deny transfer'},
]

_UPDATED_RULES_YAML = [
    {'id': 'RULE-001', 'name': 'Allow deploy'},
    {'id': 'RULE-002', 'name': 'Deny transfer'},
    {'id': 'RULE-003', 'name': 'Escalate upload'},
]


# ======================================================================
# TestLoadPolicyFile — standalone function tests
# ======================================================================

class TestLoadPolicyFile:
    """Tests for the ``load_policy_file`` standalone function."""

    def test_load_valid_file_with_parser(self, tmp_path):
        """Happy path: reads YAML, parser returns StubRule list."""
        policy_file = tmp_path / 'rules.yaml'
        _write_policy_file(policy_file, _SAMPLE_RULES_YAML)

        rules = load_policy_file(str(policy_file), parser_fn=_stub_parser)

        assert len(rules) == 2
        assert isinstance(rules[0], StubRule)
        assert rules[0].id == 'RULE-001'
        assert rules[1].id == 'RULE-002'

    def test_load_nonexistent_file_raises_policy_load_error(self, tmp_path):
        """Missing file raises PolicyLoadError, not FileNotFoundError."""
        missing = tmp_path / 'nonexistent.yaml'

        with pytest.raises(PolicyLoadError, match="Policy file not found"):
            load_policy_file(str(missing), parser_fn=_stub_parser)

    def test_load_unreadable_file_raises_policy_load_error(self, tmp_path):
        """IO error during read raises PolicyLoadError."""
        policy_file = tmp_path / 'rules.yaml'
        _write_policy_file(policy_file, _SAMPLE_RULES_YAML)

        # Simulate read failure by passing a directory as the path
        with pytest.raises(PolicyLoadError, match="Cannot read policy file"):
            load_policy_file(str(tmp_path), parser_fn=_stub_parser)

    def test_load_invalid_utf8_raises_policy_load_error(self, tmp_path):
        """Invalid UTF-8 byte sequence raises PolicyLoadError."""
        policy_file = tmp_path / 'rules.yaml'
        policy_file.write_bytes(b"\xff\xfe\x00\x12\x34")

        with pytest.raises(PolicyLoadError, match="Cannot decode policy file"):
            load_policy_file(str(policy_file), parser_fn=_stub_parser)

    def test_load_parser_error_raises_policy_load_error(self, tmp_path):
        """Parser raising an exception is wrapped in PolicyLoadError."""
        policy_file = tmp_path / 'rules.yaml'
        policy_file.write_text('valid: yaml', encoding='utf-8')

        def bad_parser(text: str) -> list:
            raise RuntimeError("parser exploded")

        with pytest.raises(PolicyLoadError, match="Failed to parse"):
            load_policy_file(str(policy_file), parser_fn=bad_parser)

    def test_load_parser_returns_non_list_raises_policy_load_error(
        self, tmp_path
    ):
        """Parser returning a non-list value raises PolicyLoadError."""
        policy_file = tmp_path / 'rules.yaml'
        policy_file.write_text('key: value', encoding='utf-8')

        def string_parser(text: str) -> Any:
            return "not a list"

        with pytest.raises(PolicyLoadError, match="Parser must return a list"):
            load_policy_file(str(policy_file), parser_fn=string_parser)

    def test_load_without_parser_fn_and_no_agsl_raises(self, tmp_path, monkeypatch):
        """parser_fn=None with agsl.parser unavailable raises PolicyLoadError."""
        import importlib
        policy_file = tmp_path / 'rules.yaml'
        _write_policy_file(policy_file, _SAMPLE_RULES_YAML)

        def mock_import_module(name: str):
            if name == 'agsl.parser':
                raise ImportError("No module named 'agsl.parser'")
            return importlib.__import__(name)

        monkeypatch.setattr(importlib, 'import_module', mock_import_module)

        with pytest.raises(PolicyLoadError, match=r"agsl\.parser"):
            load_policy_file(str(policy_file), parser_fn=None)

    def test_load_without_parser_fn_uses_real_agsl_parser(self, tmp_path):
        """parser_fn=None dynamically imports and uses agsl.parser.parse_policy."""
        policy_file = tmp_path / 'rules.agsl'
        policy_file.write_text(
            "RULE R1 : DevOpsAgent cannot deploy ON ProductionSystem -> deny ;\n",
            encoding='utf-8',
        )
        rules = load_policy_file(str(policy_file), parser_fn=None)
        assert isinstance(rules, list)
        assert len(rules) == 1
        assert rules[0].id == "R1"
        assert rules[0].principal == "DevOpsAgent"
        assert rules[0].effect == "deny"


# ======================================================================
# TestPolicyStoreLoad — initial load tests
# ======================================================================

class TestPolicyStoreLoad:
    """Tests for ``PolicyStore.load()``."""

    def test_initial_load_calls_engine_reload(self, tmp_path):
        """load() calls engine.reload() with parsed rules."""
        policy_file = tmp_path / 'rules.yaml'
        _write_policy_file(policy_file, _SAMPLE_RULES_YAML)
        engine = MockEngine()

        store = PolicyStore(
            str(policy_file), engine, parser_fn=_stub_parser,
        )
        store.load()

        assert engine.reload_count == 1
        assert len(engine.rules) == 2

    def test_initial_load_returns_rules(self, tmp_path):
        """load() returns the parsed rule list."""
        policy_file = tmp_path / 'rules.yaml'
        _write_policy_file(policy_file, _SAMPLE_RULES_YAML)
        engine = MockEngine()

        store = PolicyStore(
            str(policy_file), engine, parser_fn=_stub_parser,
        )
        rules = store.load()

        assert len(rules) == 2
        assert all(isinstance(r, StubRule) for r in rules)

    def test_initial_load_updates_mtime(self, tmp_path):
        """After load(), _last_mtime is set to the file's mtime."""
        policy_file = tmp_path / 'rules.yaml'
        _write_policy_file(policy_file, _SAMPLE_RULES_YAML)
        engine = MockEngine()

        store = PolicyStore(
            str(policy_file), engine, parser_fn=_stub_parser,
        )
        assert store._last_mtime == 0.0  # before load

        store.load()

        assert store._last_mtime == os.path.getmtime(str(policy_file))

    def test_load_file_not_found_raises(self, tmp_path):
        """load() propagates PolicyLoadError for missing files."""
        missing = tmp_path / 'nonexistent.yaml'
        engine = MockEngine()

        store = PolicyStore(
            str(missing), engine, parser_fn=_stub_parser,
        )

        with pytest.raises(PolicyLoadError, match="Policy file not found"):
            store.load()

        assert engine.reload_count == 0  # engine was never touched


# ======================================================================
# TestPolicyStoreHotReload — background watcher tests
# ======================================================================

class TestPolicyStoreHotReload:
    """
    Tests for the hot-reload watcher loop.

    Uses a tight ``interval_sec=0.1`` to keep tests fast while still
    exercising real threading behavior.
    """

    def test_file_modification_triggers_reload(self, tmp_path):
        """Modifying the policy file triggers engine.reload() with new rules."""
        policy_file = tmp_path / 'rules.yaml'
        _write_policy_file(policy_file, _SAMPLE_RULES_YAML)
        engine = MockEngine()

        store = PolicyStore(
            str(policy_file), engine, parser_fn=_stub_parser,
            interval_sec=1,  # use 1s, we'll trigger manually
        )
        store.load()
        assert engine.reload_count == 1

        # Modify file — ensure mtime actually changes
        time.sleep(0.05)
        _write_policy_file(policy_file, _UPDATED_RULES_YAML)

        # Manually trigger the check (no need to wait for thread)
        store._check_and_reload()

        assert engine.reload_count == 2
        assert len(engine.rules) == 3

    def test_unmodified_file_does_not_reload(self, tmp_path):
        """If the file hasn't changed, engine.reload() is NOT called again."""
        policy_file = tmp_path / 'rules.yaml'
        _write_policy_file(policy_file, _SAMPLE_RULES_YAML)
        engine = MockEngine()

        store = PolicyStore(
            str(policy_file), engine, parser_fn=_stub_parser,
            interval_sec=1,
        )
        store.load()
        assert engine.reload_count == 1

        # Check without modifying — should be a no-op
        store._check_and_reload()

        assert engine.reload_count == 1  # still 1

    def test_parse_error_keeps_old_rules(self, tmp_path):
        """Parse error on reload keeps the engine's existing rules intact."""
        policy_file = tmp_path / 'rules.yaml'
        _write_policy_file(policy_file, _SAMPLE_RULES_YAML)
        engine = MockEngine()

        store = PolicyStore(
            str(policy_file), engine, parser_fn=_stub_parser,
            interval_sec=1,
        )
        store.load()
        old_rules = list(engine.rules)
        assert engine.reload_count == 1

        # Overwrite with content that will cause _stub_parser to fail
        # (parser expects a list of dicts with 'id' key)
        time.sleep(0.05)
        policy_file.write_text('not: a: valid: [rule list', encoding='utf-8')

        store._check_and_reload()

        assert engine.reload_count == 1  # NOT incremented
        assert engine.rules == old_rules  # unchanged

    def test_read_error_keeps_old_rules(self, tmp_path):
        """File deletion after initial load keeps existing rules intact."""
        policy_file = tmp_path / 'rules.yaml'
        _write_policy_file(policy_file, _SAMPLE_RULES_YAML)
        engine = MockEngine()

        store = PolicyStore(
            str(policy_file), engine, parser_fn=_stub_parser,
            interval_sec=1,
        )
        store.load()
        old_rules = list(engine.rules)
        assert engine.reload_count == 1

        # Delete the file — mtime check will raise OSError
        os.remove(str(policy_file))

        store._check_and_reload()

        assert engine.reload_count == 1  # NOT incremented
        assert engine.rules == old_rules  # unchanged

    def test_unexpected_exception_in_reload_keeps_old_rules(self, tmp_path):
        """Unexpected exception during reload does not raise and keeps old rules."""
        policy_file = tmp_path / 'rules.yaml'
        _write_policy_file(policy_file, _SAMPLE_RULES_YAML)
        engine = MockEngine()

        store = PolicyStore(
            str(policy_file), engine, parser_fn=_stub_parser,
            interval_sec=1,
        )
        store.load()
        old_rules = list(engine.rules)

        # Trigger reload with an engine that raises an unexpected exception on reload
        time.sleep(0.05)
        _write_policy_file(policy_file, _UPDATED_RULES_YAML)
        engine.reload = MagicMock(side_effect=RuntimeError("Engine crashed unexpectedly"))

        # Should not raise exception
        store._check_and_reload()
        assert engine.rules == old_rules

    def test_hot_reload_via_background_thread(self, tmp_path):
        """End-to-end: background thread detects file change and reloads."""
        policy_file = tmp_path / 'rules.yaml'
        _write_policy_file(policy_file, _SAMPLE_RULES_YAML)
        engine = MockEngine()

        store = PolicyStore(
            str(policy_file), engine, parser_fn=_stub_parser,
            interval_sec=0.1,  # fast polling for test
        )
        store.load()
        assert engine.reload_count == 1

        store.start()
        try:
            # Modify file and wait for watcher to pick it up
            time.sleep(0.05)
            _write_policy_file(policy_file, _UPDATED_RULES_YAML)
            time.sleep(0.3)  # allow at least 2 poll cycles

            assert engine.reload_count >= 2
            assert len(engine.rules) == 3
        finally:
            store.stop()


# ======================================================================
# TestPolicyStoreLifecycle — thread start/stop tests
# ======================================================================

class TestPolicyStoreLifecycle:
    """Tests for ``PolicyStore.start()`` and ``stop()``."""

    def test_start_creates_daemon_thread(self, tmp_path):
        """After start(), the watcher thread is alive and a daemon."""
        policy_file = tmp_path / 'rules.yaml'
        _write_policy_file(policy_file, _SAMPLE_RULES_YAML)
        engine = MockEngine()

        store = PolicyStore(
            str(policy_file), engine, parser_fn=_stub_parser,
            interval_sec=1,
        )
        store.start()

        try:
            assert store._thread is not None
            assert store._thread.is_alive()
            assert store._thread.daemon is True
        finally:
            store.stop()

    def test_stop_terminates_thread(self, tmp_path):
        """After stop(), the watcher thread is no longer alive."""
        policy_file = tmp_path / 'rules.yaml'
        _write_policy_file(policy_file, _SAMPLE_RULES_YAML)
        engine = MockEngine()

        store = PolicyStore(
            str(policy_file), engine, parser_fn=_stub_parser,
            interval_sec=1,
        )
        store.start()
        assert store._thread.is_alive()

        store.stop()

        assert not store._thread.is_alive()

    def test_stop_is_idempotent(self, tmp_path):
        """Calling stop() multiple times does not raise."""
        policy_file = tmp_path / 'rules.yaml'
        _write_policy_file(policy_file, _SAMPLE_RULES_YAML)
        engine = MockEngine()

        store = PolicyStore(
            str(policy_file), engine, parser_fn=_stub_parser,
            interval_sec=1,
        )
        store.start()

        store.stop()
        store.stop()  # second call should be safe
        store.stop()  # third call should be safe

    def test_start_when_already_started_raises(self, tmp_path):
        """Calling start() when the thread is already running raises."""
        policy_file = tmp_path / 'rules.yaml'
        _write_policy_file(policy_file, _SAMPLE_RULES_YAML)
        engine = MockEngine()

        store = PolicyStore(
            str(policy_file), engine, parser_fn=_stub_parser,
            interval_sec=1,
        )
        store.start()

        try:
            with pytest.raises(RuntimeError, match="already running"):
                store.start()
        finally:
            store.stop()

    def test_thread_name(self, tmp_path):
        """Watcher thread has the expected name for debuggability."""
        policy_file = tmp_path / 'rules.yaml'
        _write_policy_file(policy_file, _SAMPLE_RULES_YAML)
        engine = MockEngine()

        store = PolicyStore(
            str(policy_file), engine, parser_fn=_stub_parser,
            interval_sec=1,
        )
        store.start()

        try:
            assert store._thread.name == "PolicyStore-watcher"
        finally:
            store.stop()
