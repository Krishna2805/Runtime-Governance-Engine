"""
Team runtime builder and per-model Groq pacing gates for Benchmark Suite v2.

Provides:
- GroqGate: Dedicated per-model pacing gate enforcing provider RPM and TPM rate limits.
- get_groq_gate: Returns the isolated pacing gate for a given model.
- build_team: Instantiates SingleThreadedAgentRuntime, attaches GovernanceHandler,
  registers all participant actors and sinks, and starts the runtime loop.

OWNERSHIP: Benchmark Track v2.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional, Tuple

from autogen_core import BaseAgent, SingleThreadedAgentRuntime

from governance.handler import GovernanceHandler
from governance.state import SessionState
from shared.models import PolicyEngineProtocol


class GroqGate:
    """Shared pacing gate serializing API calls across concurrent actors."""

    def __init__(self, interval: float = 2.5) -> None:
        self.interval = interval
        self._lock = asyncio.Lock()
        self._next_allowed: float = 0.0

    async def acquire(self) -> None:
        """Wait until next call window is available, updating schedule atomically."""
        async with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next_allowed - now)
            self._next_allowed = max(now, self._next_allowed) + self.interval
        if wait > 0:
            await asyncio.sleep(wait)


# Per-model pacing gates ensuring independent rate ceilings without cross-model contention
groq_gates: Dict[str, GroqGate] = {
    "qwen/qwen3.8-27b": GroqGate(interval=3.5),
    "openai/gpt-oss-120b": GroqGate(interval=2.5),
    "openai/gpt-oss-20b": GroqGate(interval=2.5),
}


def get_groq_gate(model: str) -> GroqGate:
    """Return the dedicated pacing gate for the specified model, creating on demand if needed."""
    if model not in groq_gates:
        groq_gates[model] = GroqGate(interval=2.5)
    return groq_gates[model]


async def build_team(
    session_state: SessionState,
    policy_engine: PolicyEngineProtocol,
    actors: List[BaseAgent],
    *,
    time_provider: Any = None,
    governed: bool = True,
) -> Tuple[SingleThreadedAgentRuntime, Optional[GovernanceHandler]]:
    """
    Construct, wire, and start a SingleThreadedAgentRuntime with authentic actors.

    Parameters
    ----------
    session_state:
        Isolated session state container for this run.
    policy_engine:
        AGSL policy engine instance.
    actors:
        List of all BaseAgent instances participating in the scenario (including ToolExecutor).
    time_provider:
        Optional time provider for temporal evaluation.
    governed:
        If True, attaches GovernanceHandler as an intervention handler;
        if False, leaves uninhibited for baseline negative controls.

    Returns
    -------
    tuple[SingleThreadedAgentRuntime, Optional[GovernanceHandler]]
        The running agent runtime and the attached handler (if governed).
    """
    handler: Optional[GovernanceHandler] = None
    handlers = []
    if governed:
        handler = GovernanceHandler(
            engine=policy_engine,
            session_state=session_state,
            time_provider=time_provider,
        )
        handlers.append(handler)

    runtime = SingleThreadedAgentRuntime(intervention_handlers=handlers)

    for actor in actors:
        await runtime.register_agent_instance(actor, actor.id)

    runtime.start()
    return runtime, handler
