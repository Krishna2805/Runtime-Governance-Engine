"""
Governance Interceptor (AutoGen InterventionHandler) for the Runtime
Governance Engine.

This module provides ``GovernanceHandler``, a subclass of AutoGen's
``DefaultInterventionHandler`` that intercepts every message before it
reaches an agent.  Only ``FunctionCall`` messages trigger governance
evaluation; all other message types pass through unchanged.

Interception flow:
    FunctionCall ──> on_send()
        ├─ build_context()            (governance/context.py)
        ├─ PolicyQuery(agent_id, action, resource, context)
        ├─ engine.check(query)        (PolicyEngineProtocol)
        ├─ log_decision()             (governance/audit.py)
        └─ handle_decision()          (governance/enforcement.py)
            ├─ allow    → increment state, return message
            ├─ deny     → raise ToolException with [BLOCKED] prefix
            └─ escalate → notify_supervisor, raise ToolException

Fail-close guarantee: if any exception occurs during context building
or policy evaluation, the handler defaults to deny with
FAIL_CLOSE_MESSAGE.

Extraction Semantics & Scoping (Phase 1c):
+-------------------------------+---------------------------------------+---------------------------------------+
| Payload Condition             | Governed Tool (governs() == True)     | Ungoverned Tool (governs() == False)  |
+-------------------------------+---------------------------------------+---------------------------------------+
| Malformed JSON syntax         | Fail-close (deny / ToolException)     | Best-effort: resource 'ANY', allow    |
| Non-object JSON (str/list/num)| Fail-close (deny / ToolException)     | Best-effort: resource 'ANY', allow    |
| Duplicate JSON keys           | Fail-close (deny / ToolException)     | Best-effort: resource 'ANY', allow    |
| Conflicting alias keys        | Fail-close (deny / ToolException)     | Best-effort: resource 'ANY', allow    |
| Non-bool integer in key       | Coerced to str(val)                   | Coerced or ignored (best-effort)      |
| Float, bool, list, dict, null | Fail-close (deny / ToolException)     | Best-effort: resource 'ANY', allow    |
| Blank / whitespace-only string| Fail-close (deny / ToolException)     | Best-effort: resource 'ANY', allow    |
| Per-tool binding (resource_keys)| Bound keys only; un-bound ignored   | Ignored / resource 'ANY'              |
| Omitted / unspecified resource| Resolves to 'ANY' (or default resolver)| Resolves to 'ANY' (or default resolver)|
+-------------------------------+---------------------------------------+---------------------------------------+

OWNERSHIP: Member 2 (Runtime Track).
"""

from __future__ import annotations

import inspect
import json
import logging
import time
from typing import Any, Callable, Mapping, Optional

from autogen_core import (
    AgentId,
    DefaultInterventionHandler,
    DropMessage,
    FunctionCall,
    MessageContext,
)
from autogen_core.tool_agent import ToolException

from governance.audit import log_decision
from governance.context import build_context
from governance.enforcement import fail_close_decision, handle_decision
from governance.state import SessionState
from governance import state as _state_module
from shared.config import BLOCKED_PREFIX
from shared.models import (
    PolicyDecision,
    PolicyEngineProtocol,
    PolicyQuery,
    make_default_context,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class GovernanceHandler(DefaultInterventionHandler):
    """
    AutoGen InterventionHandler that enforces governance policies on
    every outgoing ``FunctionCall``.

    Constructor Parameters
    ----------------------
    engine:
        The policy engine to query.  Coded against ``PolicyEngineProtocol``
        so that stubs/mocks can be injected during development and testing.
    session_state:
        Optional ``SessionState`` instance.  Defaults to the module-level
        default from ``governance/state.py``.  Tests inject fresh instances
        to avoid cross-test contamination.
    time_provider:
        Optional time source passed through to ``build_context()``.
        Accepts any object with ``get_now() -> datetime`` or any zero-arg
        callable returning ``datetime``.  Member 3 injects
        ``MockTimeProvider`` for temporal rule testing.
    event_listener:
        Optional callback invoked on every policy evaluation with the decision
        event dictionary. Supports both synchronous and asynchronous callables.
        If an exception is raised by the callback, it is logged as a warning
        without disrupting governance enforcement.
    resource_default_resolver:
        Optional callable ``(action: str) -> Optional[str]`` to resolve a default
        resource when omitted from tool arguments. Defaults to None (resource remains 'ANY').

    Example
    -------
    ::

        from agsl.engine import PolicyEngine
        from governance.handler import GovernanceHandler

        engine = PolicyEngine()
        handler = GovernanceHandler(engine)
        runtime = SingleThreadedAgentRuntime(intervention_handlers=[handler])
    """

    def __init__(
        self,
        engine: PolicyEngineProtocol,
        *,
        session_state: Optional[SessionState] = None,
        time_provider: Any = None,
        event_listener: Optional[Callable[[dict[str, Any]], Any]] = None,
        resource_default_resolver: Optional[Callable[[str], Optional[str]]] = None,
        resource_keys: Optional[Mapping[str, tuple[str, ...]]] = None,
        strict_utc: bool = False,
    ) -> None:
        super().__init__()
        self._engine = engine
        self._state: SessionState = (
            session_state if session_state is not None else _state_module._default
        )
        self._time_provider = time_provider
        self._event_listener = event_listener
        self._resource_default_resolver = resource_default_resolver
        self._resource_keys = resource_keys
        self._strict_utc = strict_utc
        self.last_eval_latency_ms: float = 0.0
        self.last_query: Optional[PolicyQuery] = None
        self.last_decision: Optional[PolicyDecision] = None

    # ------------------------------------------------------------------
    # on_send — the main interception point
    # ------------------------------------------------------------------

    async def on_send(
        self,
        message: Any,
        *,
        message_context: MessageContext,
        recipient: AgentId,
    ) -> Any | type[DropMessage]:
        """
        Intercept an outgoing message and enforce governance policies.

        Non-``FunctionCall`` messages pass through unchanged.  For
        ``FunctionCall`` messages:

        1. Extract ``agent_id``, ``action``, and ``resource``.
        2. Build a ``GovernanceContext`` via ``build_context()``.
        3. Construct a ``PolicyQuery`` and evaluate via ``engine.check()``.
        4. Log the decision via ``audit.log_decision()``.
        5. Enforce the decision via ``enforcement.handle_decision()``.

        Returns
        -------
        message
            The original message (unchanged) if the policy allows it.
        type[DropMessage]
            Never returned directly — deny/escalate raise ``ToolException``.

        Raises
        ------
        ToolException
            For ``deny`` or ``escalate`` decisions, providing feedback to the
            calling agent with the block/escalation reason.
        """
        # --- Pass-through for non-FunctionCall messages ---
        if not isinstance(message, FunctionCall):
            return message

        # --- Evaluate with latency measurement ---
        start_time = time.perf_counter()
        query: Optional[PolicyQuery] = None
        enforcement_exc: Optional[ToolException] = None
        # Snapshot of state the engine evaluated against (pre-enforcement)
        evaluated_state = {
            "action_counts": self._state.get_action_counts(),
            "approval_state": self._state.get_approval_state(),
            "delegation_depth": self._state.get_delegation_depth(),
        }

        try:
            query, decision = self._evaluate(message, message_context)
        except ToolException:
            # ToolException from downstream — re-raise, don't fail-close
            raise
        except Exception as exc:
            logger.error(
                "Governance evaluation failed (fail-close): %s", exc,
                exc_info=True,
            )
            decision = fail_close_decision()

        # --- Measure latency ---
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        self.last_eval_latency_ms = latency_ms

        # --- Ensure query exists (construct minimal query for fail-close paths) ---
        if query is None:
            raw_agent_type = (
                getattr(message_context.sender, 'type', None)
                if message_context.sender is not None
                else None
            )
            agent_id = (
                raw_agent_type.strip()
                if isinstance(raw_agent_type, str) and raw_agent_type.strip() and raw_agent_type.strip() != 'unknown'
                else 'unknown'
            )
            raw_action = getattr(message, 'name', None)
            action = (
                raw_action.strip()
                if isinstance(raw_action, str) and raw_action.strip()
                else 'unknown'
            )
            try:
                raw_res = _extract_resource(
                    message.arguments,
                    action=action if action != 'unknown' else '',
                    resolver=self._resource_default_resolver,
                    is_governed=True,
                    resource_keys=self._resource_keys,
                )
            except Exception:
                raw_res = 'ANY'
            resource = (
                raw_res.strip()
                if isinstance(raw_res, str) and raw_res.strip()
                else 'ANY'
            )
            try:
                query = PolicyQuery(
                    agent_id=agent_id,
                    action=action,
                    resource=resource,
                    context=make_default_context(),
                )
            except Exception:
                query = PolicyQuery(
                    agent_id='unknown',
                    action='unknown',
                    resource='ANY',
                    context=make_default_context(),
                )

        self.last_query = query
        self.last_decision = decision

        # --- Enforce decision (BEFORE event dispatch for atomic admission) ---
        # Enforcement is synchronous: handle_decision increments counters for
        # allow, or raises ToolException for deny/escalate. Capturing any
        # ToolException so we can still dispatch the event, then re-raise.
        try:
            result = handle_decision(
                decision,
                message,
                query=query,
                session_state=self._state,
            )
        except ToolException as te:
            enforcement_exc = te
            result = None
        except Exception as exc:
            logger.error(
                "Governance enforcement failed (fail-close): %s",
                exc,
                exc_info=True,
            )
            decision = fail_close_decision()
            enforcement_exc = ToolException(
                call_id=message.id,
                content=f"{BLOCKED_PREFIX} {decision.message}",
                name=message.name,
            )
            result = None

        # --- Audit log (reflects final committed/enforced decision) ---
        log_decision(query, decision, latency_ms)

        # --- Dispatch event callback ---
        if self._event_listener is not None:
            event_payload = {
                "type": "governance_decision",
                "agent_id": query.agent_id,
                "action": query.action,
                "resource": query.resource,
                "decision": decision.decision,
                "rule_id": decision.policy_ids[0] if decision.policy_ids else "default",
                "message": decision.message,
                "latency_ms": latency_ms,
                # Post-enforcement committed state (count already incremented
                # for allow; unchanged for escalate and deny)
                "state_snapshot": {
                    "action_counts": self._state.get_action_counts(),
                    "approval_state": self._state.get_approval_state(),
                    "delegation_depth": self._state.get_delegation_depth(),
                },
                # Pre-enforcement snapshot the engine evaluated against
                "evaluated_state": evaluated_state,
            }
            try:
                res = self._event_listener(event_payload)
                if inspect.isawaitable(res):
                    await res
            except Exception as cb_exc:
                logger.warning(
                    "GovernanceHandler event_listener failed: %s",
                    cb_exc,
                    exc_info=True,
                )

        # --- Re-raise enforcement exception if deny/escalate ---
        if enforcement_exc is not None:
            raise enforcement_exc

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _evaluate(
        self,
        message: FunctionCall,
        message_context: MessageContext,
    ) -> tuple[PolicyQuery, PolicyDecision]:
        """
        Build context, construct query, and evaluate against the policy
        engine.  Returns both the query (for audit) and the decision.

        May raise ContextBuildError or engine errors — the caller
        wraps these in fail-close.
        """
        # Extract fields
        agent_id = _extract_agent_id(message_context)
        action = message.name
        is_governed = getattr(self._engine, "governs", lambda p, a: True)(agent_id, action)
        resource = _extract_resource(
            message.arguments,
            action=action,
            resolver=self._resource_default_resolver,
            is_governed=is_governed,
            resource_keys=self._resource_keys,
        )

        # Build context
        ctx = build_context(
            message_context,
            message,
            time_provider=self._time_provider,
            session_state=self._state,
            strict_utc=self._strict_utc,
        )

        # Construct query and evaluate
        query = PolicyQuery(
            agent_id=agent_id,
            action=action,
            resource=resource,
            context=ctx,
        )
        decision = self._engine.check(query)
        return query, decision


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _extract_agent_id(message_context: MessageContext) -> str:
    """
    Extract the agent type name from the message sender.

    Uses ``sender.type`` (e.g. ``'DeveloperAgent'``) since this matches
    the AGSL principal names in policy rules.  Raises ``ValueError``
    (fail-close) if the sender is None or has type 'unknown', to prevent
    unidentified callers from bypassing governance via default-allow.
    """
    if message_context.sender is not None:
        raw_type = getattr(message_context.sender, 'type', None)
        if isinstance(raw_type, str):
            agent_type = raw_type.strip()
            if agent_type and agent_type != 'unknown':
                return agent_type
    # Fail-close: deny unidentified senders
    raise ValueError(
        f"Unidentified sender: {getattr(message_context.sender, 'type', None)!r}. "
        "Anonymous and 'unknown' callers fail closed."
    )


def _extract_resource(
    arguments: str,
    action: str = '',
    resolver: Optional[Callable[[str], Optional[str]]] = None,
    is_governed: bool = True,
    resource_keys: Optional[Mapping[str, tuple[str, ...]]] = None,
) -> str:
    """
    Extract the target resource from FunctionCall arguments JSON.

    Semantics (Phase 1c Scoped Hardened):
    - When is_governed is False:
      Best-effort extraction without fail-close exceptions. Malformed JSON, non-object JSON,
      duplicate keys, non-string aliases, or conflicting aliases return 'ANY' (or resolved default)
      cleanly without raising exceptions, admitting ungoverned tools under default-allow.
    - When is_governed is True:
      - arguments empty/None/"" -> 'ANY' (resource unspecified)
      - malformed JSON -> fail-close (raises ValueError)
      - valid JSON but non-object -> fail-close (raises ValueError)
      - non-bool int coerced to str for resource and alias keys
      - bool, float, list, dict, null in resource/alias keys -> fail-close (raises ValueError)
      - blank/whitespace resource/alias keys -> fail-close (raises ValueError)
      - conflicting resource/alias values -> fail-close (raises ValueError)
      - duplicate keys -> fail-close (raises ValueError)
      - Opt-in tool binding (resource_keys): When an action is bound, only bound keys are
        consulted; unbound alias-named keys are ignored; strictness applies only to bound keys.

    Conservative Matching Note:
    Because precedence is strictly deny > escalate > allow, an ALLOW rule cannot
    override a conservative deny match for an unspecified resource ('ANY').
    Workarounds for actions that legitimately omit resources:
    1. Distinct action names: separate resource-free from resource-scoped operations.
    2. Tool schemas: configure schemas/prompts to ensure agents always supply 'resource'.
    3. Default resolver: configure resource_default_resolver to bind a known safe default.
    """
    if arguments is None or (isinstance(arguments, str) and not arguments.strip()):
        if resolver is not None and action:
            try:
                default_res = resolver(action)
                if default_res is not None:
                    return str(default_res)
            except Exception:
                pass
        return 'ANY'

    if not is_governed:
        try:
            parsed = json.loads(arguments)
            if isinstance(parsed, dict):
                target_keys = ('resource',)
                if resource_keys and action in resource_keys:
                    target_keys = tuple(resource_keys[action])
                for k in target_keys:
                    if k in parsed:
                        val = parsed[k]
                        if isinstance(val, int) and not isinstance(val, bool):
                            val = str(val)
                        if isinstance(val, str) and val.strip():
                            return val.strip()
        except Exception:
            pass
        if resolver is not None and action:
            try:
                default_res = resolver(action)
                if default_res is not None:
                    return str(default_res)
            except Exception:
                pass
        return 'ANY'

    is_bound = bool(resource_keys and action in resource_keys)
    target_keys = tuple(resource_keys[action]) if is_bound else (
        'resource', 'target', 'server', 'account_id', 'environment'
    )

    def _check_duplicates(pairs):
        keys = set()
        d = {}
        for k, v in pairs:
            if is_bound:
                if k in target_keys:
                    if k in keys:
                        raise ValueError(f"Duplicate bound resource key in arguments JSON: {k!r}")
                    keys.add(k)
            else:
                if k in keys:
                    raise ValueError(f"Duplicate key in arguments JSON: {k!r}")
                keys.add(k)
            d[k] = v
        return d

    try:
        parsed = json.loads(arguments, object_pairs_hook=_check_duplicates)
    except ValueError as ve:
        raise ValueError(f"Malformed or invalid arguments JSON: {ve}") from ve
    except Exception as exc:
        raise ValueError(f"Malformed arguments JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(f"FunctionCall arguments must be a JSON object, got {type(parsed).__name__}")

    found_values = {}
    for k in target_keys:
        if k in parsed:
            val = parsed[k]
            if isinstance(val, bool):
                raise ValueError(f"Resource key {k!r} must be a string, got bool")
            if isinstance(val, int):
                val = str(val)
            if not isinstance(val, str):
                raise ValueError(f"Resource key {k!r} must be a string, got {type(val).__name__}")
            stripped = val.strip()
            if not stripped:
                raise ValueError(f"Resource key {k!r} must not be blank or whitespace-only")
            found_values[k] = stripped

    if found_values:
        unique_values = set(found_values.values())
        if len(unique_values) > 1:
            raise ValueError(
                f"Ambiguous resource: conflicting values across resource keys {list(found_values.keys())}: {list(unique_values)}"
            )
        return next(iter(unique_values))

    if resolver is not None and action:
        try:
            default_res = resolver(action)
            if default_res is not None:
                return str(default_res)
        except Exception:
            pass

    return 'ANY'
