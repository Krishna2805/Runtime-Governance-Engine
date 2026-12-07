"""
Policy store with hot-reload for the Runtime Governance Engine.

This module provides two things:
1. ``load_policy_file()`` — a standalone function that reads a policy
   file from disk and runs it through a parser to obtain rule objects.
2. ``PolicyStore`` — a class that wraps the load function, manages an
   engine reference, and runs a background daemon thread to detect
   file changes and trigger atomic rule reloads.

OWNERSHIP: Member 2 (Runtime Track).
Other members import ``PolicyStore`` but never modify this file.

DESIGN DECISIONS:
- Rules are opaque ``List[Any]``.  The store never inspects rule
  internals — it is a pipeline from disk → parser → engine.
- Parser injection via ``parser_fn`` keeps us decoupled from Member 1's
  ``agsl.parser`` module until Integration Step 3.
- Double-buffered reload (H-01): new rules are fully parsed before
  ``engine.reload()`` is called.  Old rules are never cleared first.
- ``threading.Event`` for shutdown (H-05): ``Event.wait(timeout)``
  replaces ``time.sleep()`` so the watcher thread responds to shutdown
  signals within milliseconds.
"""

from __future__ import annotations

import importlib
import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, List, Optional

from shared.config import AUDIT_LOGGER_NAME, POLICY_RELOAD_INTERVAL_SEC
from shared.exceptions import PolicyLoadError
from shared.models import PolicyEngineProtocol


# ---------------------------------------------------------------------------
# Module-level logger — uses the shared audit logger name
# ---------------------------------------------------------------------------

_logger = logging.getLogger(AUDIT_LOGGER_NAME)


# ---------------------------------------------------------------------------
# Standalone loader function
# ---------------------------------------------------------------------------

def load_policy_file(
    path: str,
    parser_fn: Optional[Callable[[str], List[Any]]] = None,
) -> List[Any]:
    """
    Read a policy file from disk and parse it into rule objects.

    Args:
        path: Filesystem path to the policy file (AGSL).
        parser_fn: Optional callable that accepts raw file text and
            returns a ``list`` of rule objects.  If *None*, the function
            dynamically imports ``agsl.parser.parse_policy``.

    Returns:
        A list of parsed rule objects (opaque — the store never
        inspects their fields).

    Raises:
        PolicyLoadError: If the file cannot be read, the parser is
            unavailable, the parser raises an exception, or the parser
            returns a non-list value.
    """
    # --- resolve parser ---------------------------------------------------
    if parser_fn is None:
        parser_fn = _resolve_default_parser()

    # --- read file --------------------------------------------------------
    raw_text = _read_file(path)

    # --- parse ------------------------------------------------------------
    rules = _run_parser(parser_fn, raw_text, path)

    # --- validate output --------------------------------------------------
    if not isinstance(rules, list):
        raise PolicyLoadError(
            f"Parser must return a list of rules, got {type(rules).__name__} "
            f"for file: {path}"
        )

    return rules


# ---------------------------------------------------------------------------
# Internal helpers for load_policy_file
# ---------------------------------------------------------------------------

def _resolve_default_parser() -> Callable[[str], List[Any]]:
    """
    Dynamically import ``parse_policy`` from ``agsl.parser``.

    Raises:
        PolicyLoadError: If ``agsl.parser`` is not installed / importable.
    """
    try:
        module = importlib.import_module('agsl.parser')
        fn = getattr(module, 'parse_policy', None)
        if fn is None:
            raise PolicyLoadError(
                "agsl.parser module exists but has no 'parse_policy' function"
            )
        return fn  # type: ignore[return-value]
    except ImportError as exc:
        raise PolicyLoadError(
            "agsl.parser is not available — install it or provide a "
            "parser_fn argument"
        ) from exc


def _read_file(path: str) -> str:
    """
    Read the full text of a file.

    Raises:
        PolicyLoadError: On ``FileNotFoundError``, ``UnicodeDecodeError``, or any ``OSError``.
    """
    try:
        return Path(path).read_text(encoding='utf-8')
    except FileNotFoundError as exc:
        raise PolicyLoadError(
            f"Policy file not found: {path}"
        ) from exc
    except UnicodeDecodeError as exc:
        raise PolicyLoadError(
            f"Cannot decode policy file: {path}: {exc}"
        ) from exc
    except OSError as exc:
        raise PolicyLoadError(
            f"Cannot read policy file: {path}: {exc}"
        ) from exc


def _run_parser(
    parser_fn: Callable[[str], List[Any]],
    raw_text: str,
    path: str,
) -> List[Any]:
    """
    Call the parser function, wrapping any exception in PolicyLoadError.

    Raises:
        PolicyLoadError: If the parser raises any exception.
    """
    try:
        return parser_fn(raw_text)
    except PolicyLoadError:
        # Re-raise without double-wrapping
        raise
    except Exception as exc:
        raise PolicyLoadError(
            f"Failed to parse policy file: {path}: {exc}"
        ) from exc


# ======================================================================
# PolicyStore — lifecycle manager for policy loading & hot-reload
# ======================================================================

class PolicyStore:
    """
    Manages policy file loading, engine reloading, and background
    file-change detection.

    Usage::

        engine = MyPolicyEngine()
        store = PolicyStore("policies/policies.yaml", engine, parser_fn=my_parser)
        store.load()          # initial load + engine.reload()
        store.start()         # start background watcher thread
        ...
        store.stop()          # graceful shutdown

    Args:
        path: Filesystem path to the policy file.
        engine: Any object satisfying ``PolicyEngineProtocol``
            (must have ``check()`` and ``reload()`` methods).
        parser_fn: Optional parser callable (see ``load_policy_file``).
        interval_sec: Polling interval in seconds for file mtime checks.
    """

    def __init__(
        self,
        path: str,
        engine: PolicyEngineProtocol,
        parser_fn: Optional[Callable[[str], List[Any]]] = None,
        interval_sec: int = POLICY_RELOAD_INTERVAL_SEC,
    ) -> None:
        self._path = path
        self._engine = engine
        self._parser_fn = parser_fn
        self._interval_sec = interval_sec

        # Graceful shutdown signal (H-05)
        self._stop_event = threading.Event()

        # Watcher thread reference
        self._thread: Optional[threading.Thread] = None

        # Track last-known file modification time
        self._last_mtime: float = 0.0

        # Logger for reload events
        self._logger = logging.getLogger(AUDIT_LOGGER_NAME)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self) -> List[Any]:
        """
        Perform the initial policy load and push rules to the engine.

        Reads the policy file, parses it, calls ``engine.reload(rules)``,
        and records the file's modification time.

        Returns:
            The list of parsed rule objects.

        Raises:
            PolicyLoadError: If the file cannot be read or parsed.
        """
        rules = load_policy_file(self._path, self._parser_fn)
        self._engine.reload(rules)
        self._last_mtime = os.path.getmtime(self._path)
        self._logger.info(
            "PolicyStore: initial load complete — %d rule(s) from %s",
            len(rules),
            self._path,
        )
        return rules

    def start(self) -> None:
        """
        Launch the background file-watcher daemon thread.

        Raises:
            RuntimeError: If the watcher is already running.
        """
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError(
                "PolicyStore watcher is already running — call stop() first"
            )
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._watch_loop,
            name="PolicyStore-watcher",
            daemon=True,
        )
        self._thread.start()
        self._logger.info(
            "PolicyStore: watcher started (interval=%ds, file=%s)",
            self._interval_sec,
            self._path,
        )

    def stop(self, timeout: float = 2.0) -> None:
        """
        Signal the watcher thread to stop and wait for it to finish.

        Idempotent — safe to call multiple times or when never started.

        Args:
            timeout: Maximum seconds to wait for the thread to join.
        """
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._logger.info("PolicyStore: watcher stopped")

    # ------------------------------------------------------------------
    # Private — background watcher loop
    # ------------------------------------------------------------------

    def _watch_loop(self) -> None:
        """
        Polling loop that checks file mtime and triggers reload.

        Uses ``Event.wait(timeout)`` instead of ``time.sleep()`` so the
        thread responds to shutdown signals within one interval.
        """
        while not self._stop_event.wait(timeout=self._interval_sec):
            try:
                self._check_and_reload()
            except Exception as exc:
                self._logger.error(
                    "PolicyStore: unexpected error in watcher loop for %s: %s",
                    self._path,
                    exc,
                    exc_info=True,
                )

    def _check_and_reload(self) -> None:
        """
        Double-buffered reload (H-01): compare mtime, parse new rules,
        then atomically swap via ``engine.reload()``.

        On ANY error (file read, parse, mtime check), the existing
        rules in the engine are preserved — we never leave the engine
        in a zero-rule state.
        """
        try:
            current_mtime = os.path.getmtime(self._path)
        except OSError as exc:
            self._logger.warning(
                "PolicyStore: cannot stat policy file %s: %s — "
                "keeping existing rules",
                self._path,
                exc,
            )
            return

        if current_mtime <= self._last_mtime:
            return  # file unchanged

        # --- file has been modified — attempt reload ---
        try:
            new_rules = load_policy_file(self._path, self._parser_fn)
        except PolicyLoadError as exc:
            self._logger.warning(
                "PolicyStore: reload failed for %s: %s — "
                "keeping existing rules",
                self._path,
                exc,
            )
            return
        except Exception as exc:
            self._logger.error(
                "PolicyStore: unexpected error reloading %s: %s — "
                "keeping existing rules",
                self._path,
                exc,
                exc_info=True,
            )
            return

        # Atomic swap — old rules remain in engine until this call
        try:
            self._engine.reload(new_rules)
            self._last_mtime = current_mtime
            self._logger.info(
                "PolicyStore: hot-reload complete — %d rule(s) from %s",
                len(new_rules),
                self._path,
            )
        except Exception as exc:
            self._logger.error(
                "PolicyStore: engine reload failed for %s: %s — "
                "keeping existing rules",
                self._path,
                exc,
                exc_info=True,
            )
            return
