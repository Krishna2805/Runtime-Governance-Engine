"""
Unit tests for governance/state.py — Thread-safe session state.

Tests cover:
1. Basic operations for all four state categories
2. Return-copy safety (mutating returned values doesn't corrupt state)
3. Concurrency safety (multi-threaded increment produces exact count)
4. Session reset clears everything
5. Edge cases (unknown keys, repeated resets)

REQUIRED BY WORK DIVISION DOC:
  "Write a concurrency unit test: 2 threads each calling
   increment_action('deploy') 1000 times — assert final count
   is exactly 2000."
"""

import threading

import pytest

from governance.state import SessionState, reset_session_state
from governance import state as state_module
from shared.exceptions import ValidationError


# ======================================================================
# Fixtures
# ======================================================================

@pytest.fixture(autouse=True)
def clean_module_state():
    """Reset the module-level default state before and after each test."""
    reset_session_state()
    yield
    reset_session_state()


@pytest.fixture
def fresh_state():
    """Provide a fresh SessionState instance for isolated testing."""
    return SessionState()


# ======================================================================
# Action Counts
# ======================================================================

class TestActionCounts:
    """Tests for increment_action, get_action_counts, get_action_count."""

    def test_increment_returns_new_count(self, fresh_state: SessionState):
        assert fresh_state.increment_action('deploy') == 1
        assert fresh_state.increment_action('deploy') == 2
        assert fresh_state.increment_action('deploy') == 3

    def test_independent_action_types(self, fresh_state: SessionState):
        fresh_state.increment_action('deploy')
        fresh_state.increment_action('deploy')
        fresh_state.increment_action('upload')
        assert fresh_state.get_action_count('deploy') == 2
        assert fresh_state.get_action_count('upload') == 1

    def test_get_action_counts_returns_all(self, fresh_state: SessionState):
        fresh_state.increment_action('deploy')
        fresh_state.increment_action('upload')
        fresh_state.increment_action('upload')
        counts = fresh_state.get_action_counts()
        assert counts == {'deploy': 1, 'upload': 2}

    def test_get_action_count_unknown_type_returns_zero(
        self, fresh_state: SessionState
    ):
        assert fresh_state.get_action_count('nonexistent') == 0

    def test_get_action_counts_returns_copy(self, fresh_state: SessionState):
        """Mutating the returned dict must NOT affect internal state."""
        fresh_state.increment_action('deploy')
        returned = fresh_state.get_action_counts()
        returned['deploy'] = 999
        returned['hacked'] = 42
        assert fresh_state.get_action_count('deploy') == 1
        assert fresh_state.get_action_count('hacked') == 0

    def test_module_level_increment_action(self):
        """Test the module-level convenience function."""
        assert state_module.increment_action('test') == 1
        assert state_module.increment_action('test') == 2
        assert state_module.get_action_count('test') == 2


# ======================================================================
# Approval State
# ======================================================================

class TestApprovalState:
    """Tests for set_approval, get_approval_state, is_approved."""

    def test_set_and_check_approval(self, fresh_state: SessionState):
        fresh_state.set_approval('ManagerAgent', True)
        assert fresh_state.is_approved('ManagerAgent') is True

    def test_default_not_approved(self, fresh_state: SessionState):
        assert fresh_state.is_approved('UnknownAgent') is False

    def test_revoke_approval(self, fresh_state: SessionState):
        fresh_state.set_approval('ManagerAgent', True)
        fresh_state.set_approval('ManagerAgent', False)
        assert fresh_state.is_approved('ManagerAgent') is False

    def test_multiple_agents(self, fresh_state: SessionState):
        fresh_state.set_approval('ManagerAgent', True)
        fresh_state.set_approval('SecurityAgent', False)
        state = fresh_state.get_approval_state()
        assert state == {'ManagerAgent': True, 'SecurityAgent': False}

    def test_get_approval_state_returns_copy(self, fresh_state: SessionState):
        """Mutating the returned dict must NOT affect internal state."""
        fresh_state.set_approval('ManagerAgent', True)
        returned = fresh_state.get_approval_state()
        returned['ManagerAgent'] = False
        assert fresh_state.is_approved('ManagerAgent') is True

    def test_module_level_approval(self):
        """Test the module-level convenience functions."""
        state_module.set_approval('TestAgent', True)
        assert state_module.is_approved('TestAgent') is True
        assert state_module.get_approval_state() == {'TestAgent': True}


# ======================================================================
# Delegation Depth
# ======================================================================

class TestDelegationDepth:
    """Tests for increment_delegation, get_delegation_depth."""

    def test_initial_depth_is_zero(self, fresh_state: SessionState):
        assert fresh_state.get_delegation_depth() == 0

    def test_increment_returns_new_depth(self, fresh_state: SessionState):
        assert fresh_state.increment_delegation() == 1
        assert fresh_state.increment_delegation() == 2
        assert fresh_state.increment_delegation() == 3

    def test_get_delegation_depth_after_increments(
        self, fresh_state: SessionState
    ):
        fresh_state.increment_delegation()
        fresh_state.increment_delegation()
        assert fresh_state.get_delegation_depth() == 2

    def test_module_level_delegation(self):
        """Test the module-level convenience functions."""
        assert state_module.get_delegation_depth() == 0
        assert state_module.increment_delegation() == 1
        assert state_module.get_delegation_depth() == 1


# ======================================================================
# Escalation Queue
# ======================================================================

class TestEscalationQueue:
    """Tests for add_escalation, get_escalation_queue, get_escalation_count."""

    def test_initially_empty(self, fresh_state: SessionState):
        assert fresh_state.get_escalation_queue() == []
        assert fresh_state.get_escalation_count() == 0

    def test_add_and_retrieve(self, fresh_state: SessionState):
        entry = {
            'agent_id': 'FinanceAgent',
            'action': 'transferFunds',
            'resource': 'AccountB',
        }
        fresh_state.add_escalation(entry)
        queue = fresh_state.get_escalation_queue()
        assert len(queue) == 1
        assert queue[0] == entry

    def test_multiple_escalations(self, fresh_state: SessionState):
        fresh_state.add_escalation({'id': 1})
        fresh_state.add_escalation({'id': 2})
        fresh_state.add_escalation({'id': 3})
        assert fresh_state.get_escalation_count() == 3

    def test_get_escalation_queue_returns_copy(
        self, fresh_state: SessionState
    ):
        """Mutating the returned list must NOT affect internal state."""
        fresh_state.add_escalation({'id': 1})
        returned = fresh_state.get_escalation_queue()
        returned.clear()
        assert fresh_state.get_escalation_count() == 1

    def test_module_level_escalation(self):
        """Test the module-level convenience functions."""
        state_module.add_escalation({'test': True})
        assert state_module.get_escalation_count() == 1
        assert state_module.get_escalation_queue()[0] == {'test': True}


# ======================================================================
# Session Reset
# ======================================================================

class TestSessionReset:
    """Tests for reset / reset_session_state."""

    def test_reset_clears_action_counts(self, fresh_state: SessionState):
        fresh_state.increment_action('deploy')
        fresh_state.increment_action('upload')
        fresh_state.reset()
        assert fresh_state.get_action_counts() == {}

    def test_reset_clears_approval_state(self, fresh_state: SessionState):
        fresh_state.set_approval('ManagerAgent', True)
        fresh_state.reset()
        assert fresh_state.get_approval_state() == {}
        assert fresh_state.is_approved('ManagerAgent') is False

    def test_reset_clears_delegation_depth(self, fresh_state: SessionState):
        fresh_state.increment_delegation()
        fresh_state.increment_delegation()
        fresh_state.reset()
        assert fresh_state.get_delegation_depth() == 0

    def test_reset_clears_escalation_queue(self, fresh_state: SessionState):
        fresh_state.add_escalation({'id': 1})
        fresh_state.reset()
        assert fresh_state.get_escalation_queue() == []
        assert fresh_state.get_escalation_count() == 0

    def test_reset_is_idempotent(self, fresh_state: SessionState):
        """Calling reset multiple times should be safe."""
        fresh_state.reset()
        fresh_state.reset()
        assert fresh_state.get_action_counts() == {}
        assert fresh_state.get_delegation_depth() == 0

    def test_usable_after_reset(self, fresh_state: SessionState):
        """State should function normally after being reset."""
        fresh_state.increment_action('deploy')
        fresh_state.reset()
        assert fresh_state.increment_action('deploy') == 1

    def test_module_level_reset(self):
        """Test the module-level reset function."""
        state_module.increment_action('test')
        state_module.set_approval('Agent', True)
        state_module.increment_delegation()
        state_module.add_escalation({'test': True})

        reset_session_state()

        assert state_module.get_action_counts() == {}
        assert state_module.get_approval_state() == {}
        assert state_module.get_delegation_depth() == 0
        assert state_module.get_escalation_queue() == []


# ======================================================================
# Concurrency Tests
# ======================================================================

class TestConcurrency:
    """
    Thread-safety verification.

    REQUIRED: "2 threads each calling increment_action('deploy') 1000 times
    — assert final count is exactly 2000."
    """

    def test_concurrent_increment_action_2_threads(
        self, fresh_state: SessionState
    ):
        """Two threads × 1000 increments = exactly 2000."""
        iterations = 1000

        def worker():
            for _ in range(iterations):
                fresh_state.increment_action('deploy')

        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert fresh_state.get_action_count('deploy') == 2000

    def test_concurrent_increment_action_4_threads(
        self, fresh_state: SessionState
    ):
        """Four threads × 500 increments = exactly 2000."""
        iterations = 500
        threads = []

        def worker():
            for _ in range(iterations):
                fresh_state.increment_action('deploy')

        for _ in range(4):
            t = threading.Thread(target=worker)
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        assert fresh_state.get_action_count('deploy') == 2000

    def test_concurrent_delegation_increment(
        self, fresh_state: SessionState
    ):
        """Two threads × 500 delegation increments = exactly 1000."""
        iterations = 500

        def worker():
            for _ in range(iterations):
                fresh_state.increment_delegation()

        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert fresh_state.get_delegation_depth() == 1000

    def test_concurrent_mixed_operations(self, fresh_state: SessionState):
        """
        Multiple threads performing different state operations simultaneously.
        Verifies no deadlocks or data corruption under mixed workload.
        """
        iterations = 200

        def action_worker():
            for _ in range(iterations):
                fresh_state.increment_action('deploy')

        def approval_worker():
            for i in range(iterations):
                fresh_state.set_approval(f'Agent{i}', True)

        def delegation_worker():
            for _ in range(iterations):
                fresh_state.increment_delegation()

        def escalation_worker():
            for i in range(iterations):
                fresh_state.add_escalation({'id': i})

        threads = [
            threading.Thread(target=action_worker),
            threading.Thread(target=approval_worker),
            threading.Thread(target=delegation_worker),
            threading.Thread(target=escalation_worker),
        ]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert fresh_state.get_action_count('deploy') == iterations
        assert len(fresh_state.get_approval_state()) == iterations
        assert fresh_state.get_delegation_depth() == iterations
        assert fresh_state.get_escalation_count() == iterations


# ======================================================================
# Input Validation Tests
# ======================================================================

class TestInputValidation:
    """Tests that invalid inputs are properly rejected with ValidationError."""

    def test_increment_action_empty_string_rejected(
        self, fresh_state: SessionState
    ):
        with pytest.raises(ValidationError, match='non-empty string'):
            fresh_state.increment_action('')

    def test_increment_action_whitespace_only_rejected(
        self, fresh_state: SessionState
    ):
        with pytest.raises(ValidationError, match='non-empty string'):
            fresh_state.increment_action('   ')

    def test_increment_action_non_string_rejected(
        self, fresh_state: SessionState
    ):
        with pytest.raises(ValidationError):
            fresh_state.increment_action(123)  # type: ignore[arg-type]

    def test_set_approval_empty_string_rejected(
        self, fresh_state: SessionState
    ):
        with pytest.raises(ValidationError, match='non-empty string'):
            fresh_state.set_approval('', True)

    def test_set_approval_whitespace_only_rejected(
        self, fresh_state: SessionState
    ):
        with pytest.raises(ValidationError, match='non-empty string'):
            fresh_state.set_approval('   ', True)

    def test_set_approval_non_string_rejected(
        self, fresh_state: SessionState
    ):
        with pytest.raises(ValidationError):
            fresh_state.set_approval(None, True)  # type: ignore[arg-type]

    def test_valid_inputs_still_work(self, fresh_state: SessionState):
        """Confirm validation doesn't break legitimate usage."""
        assert fresh_state.increment_action('deploy') == 1
        fresh_state.set_approval('ManagerAgent', True)
        assert fresh_state.is_approved('ManagerAgent') is True


# ======================================================================
# Deep Copy Safety Tests
# ======================================================================

class TestDeepCopySafety:
    """Tests that returned escalation entries are deep copies."""

    def test_mutating_returned_entry_dict_does_not_affect_state(
        self, fresh_state: SessionState
    ):
        """Modifying a dict inside the returned queue must not corrupt state."""
        original_entry = {'agent_id': 'FinanceAgent', 'action': 'transfer'}
        fresh_state.add_escalation(original_entry)

        # Get the queue and mutate the dict inside it
        returned_queue = fresh_state.get_escalation_queue()
        returned_queue[0]['agent_id'] = 'HACKED'
        returned_queue[0]['injected'] = 'evil'

        # Internal state must be unchanged
        internal_queue = fresh_state.get_escalation_queue()
        assert internal_queue[0]['agent_id'] == 'FinanceAgent'
        assert 'injected' not in internal_queue[0]

