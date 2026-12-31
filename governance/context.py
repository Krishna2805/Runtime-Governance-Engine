"""
Message Context Builder for the Runtime Governance Engine.

This module is the ONLY place GovernanceContext is constructed at runtime.
It extracts metadata from AutoGen's MessageContext and FunctionCall objects,
reads current session state, and returns a fully-populated GovernanceContext.

Key responsibilities:
- Timestamp resolution (via injectable TimeProvider or UTC fallback)
- risk_score extraction from FunctionCall.arguments JSON with clamping
- Session state snapshot (approval_state, action_counts, delegation_depth)
- Sender metadata propagation (sender ID, message ID in extra)

OWNERSHIP: Member 2 (Runtime Track).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from autogen_core import FunctionCall, MessageContext

from governance import state as _state_module
from governance.state import SessionState
from shared.config import (
    CTX_ACTION_COUNTS,
    CTX_APPROVAL_STATE,
    CTX_DELEGATION_DEPTH,
    CTX_EXTRA,
    CTX_RISK_SCORE,
    CTX_TIMESTAMP,
    DEFAULT_RISK_SCORE,
    MAX_RISK_SCORE,
)
from shared.exceptions import ContextBuildError
from shared.models import GovernanceContext

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_context(
    message_context: MessageContext,
    message: FunctionCall,
    *,
    time_provider: Any = None,
    session_state: Optional[SessionState] = None,
    strict_utc: bool = False,
) -> GovernanceContext:
    """
    Build a GovernanceContext from an AutoGen message intercept.

    This is the **sole runtime constructor** of GovernanceContext. The
    GovernanceHandler in ``governance/handler.py`` calls this on every
    intercepted ``FunctionCall`` before constructing a ``PolicyQuery``.

    Parameters
    ----------
    message_context:
        AutoGen's ``MessageContext`` containing sender identity, message ID,
        and other routing metadata.
    message:
        The ``FunctionCall`` being intercepted.  ``message.arguments`` is a
        JSON string from which ``risk_score`` and other fields are extracted.
    time_provider:
        Optional time source for deterministic testing.  Accepts any object
        with a ``get_now() -> datetime`` method (e.g. Member 3's
        ``TimeProvider`` / ``MockTimeProvider``) or any zero-argument callable
        returning a ``datetime``.  Falls back to ``datetime.now(timezone.utc)``
        when ``None``.
    session_state:
        Optional ``SessionState`` instance to read approval state, action
        counts, and delegation depth from.  Falls back to the module-level
        default instance in ``governance/state.py`` when ``None``.

    Returns
    -------
    GovernanceContext
        A fully-populated context dictionary ready for ``PolicyQuery``.

    Raises
    ------
    ContextBuildError
        If any step fails (JSON parse of arguments, timestamp resolution,
        state reads).  The handler's fail-close wrapper catches this.
    """
    try:
        # ----- Resolve state source -----
        ss: SessionState = (
            session_state if session_state is not None else _state_module._default
        )

        # ----- Resolve timestamp -----
        timestamp = _resolve_timestamp(time_provider)

        # ----- Parse arguments JSON -----
        args_dict = _parse_arguments(message.arguments)

        # ----- Extract risk_score with clamping (V-03) -----
        risk_score = _extract_risk_score(args_dict)

        # ----- Read session state (thread-safe copies) -----
        approval_state: Dict[str, bool] = ss.get_approval_state()
        action_counts: Dict[str, int] = ss.get_action_counts()
        delegation_depth: int = ss.get_delegation_depth()

        # ----- Build extra metadata -----
        sender_str = str(message_context.sender) if message_context.sender else 'unknown'
        extra: Dict[str, Any] = {
            'sender': sender_str,
            'message_id': message_context.message_id,
        }

        # ----- Assemble context -----
        ctx: GovernanceContext = {
            CTX_TIMESTAMP: timestamp,
            CTX_RISK_SCORE: risk_score,
            CTX_APPROVAL_STATE: approval_state,
            CTX_DELEGATION_DEPTH: delegation_depth,
            CTX_ACTION_COUNTS: action_counts,
            CTX_EXTRA: extra,
        }
        if strict_utc:
            ctx['strict_utc'] = True
        return ctx

    except ContextBuildError:
        # Re-raise our own errors without wrapping
        raise
    except Exception as exc:
        raise ContextBuildError(
            f"Failed to build GovernanceContext: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _resolve_timestamp(time_provider: Any) -> datetime:
    """
    Resolve the current timestamp from the given time provider.

    Supports three calling conventions (duck-typed):
    1. Object with a ``get_now()`` method (Member 3's ``TimeProvider``).
    2. Any zero-argument callable returning ``datetime``.
    3. ``None`` → ``datetime.now(timezone.utc)``.
    """
    if time_provider is None:
        return datetime.now(timezone.utc)

    # Duck-type: try .get_now() first (Member 3's TimeProvider)
    if hasattr(time_provider, 'get_now'):
        return time_provider.get_now()

    # Fall back to treating it as a callable
    if callable(time_provider):
        return time_provider()

    raise ContextBuildError(
        f"time_provider must have a get_now() method or be callable, "
        f"got {type(time_provider).__name__}"
    )


def _parse_arguments(arguments: str) -> Dict[str, Any]:
    """
    Parse the JSON arguments string from a FunctionCall.

    Returns an empty dict if arguments is empty, None, or invalid JSON.
    Invalid JSON is silently handled (logged at DEBUG) since many
    FunctionCall arguments may not contain governance-relevant fields.
    """
    if not arguments:
        return {}

    try:
        parsed = json.loads(arguments)
        if isinstance(parsed, dict):
            return parsed
        # Non-dict JSON (e.g., a list or scalar) — treat as empty
        logger.debug(
            "FunctionCall.arguments parsed to non-dict type %s, ignoring",
            type(parsed).__name__,
        )
        return {}
    except (json.JSONDecodeError, TypeError):
        logger.debug(
            "FunctionCall.arguments is not valid JSON: %.100s", arguments
        )
        return {}


def _extract_risk_score(args_dict: Dict[str, Any]) -> float:
    """
    Extract and clamp risk_score from parsed FunctionCall arguments.

    The risk_score is clamped to [0.0, MAX_RISK_SCORE] as the secondary
    enforcement point for V-03 (primary clamp is in make_default_context()).

    Returns DEFAULT_RISK_SCORE (0.0) if risk_score is absent or non-numeric.
    """
    raw = args_dict.get('risk_score')
    if raw is None:
        return DEFAULT_RISK_SCORE

    try:
        score = float(raw)
    except (TypeError, ValueError):
        logger.debug(
            "risk_score is not numeric (%r), defaulting to %s",
            raw, DEFAULT_RISK_SCORE,
        )
        return DEFAULT_RISK_SCORE

    # Clamp to valid range (V-03)
    return max(0.0, min(MAX_RISK_SCORE, score))
