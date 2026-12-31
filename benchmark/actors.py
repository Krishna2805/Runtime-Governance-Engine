"""
Actor definitions for Benchmark Suite v2.

Provides:
- ToolExecutor: The authoritative sink actor that records execution ground truth.
- StubActor: Deterministic actor sending pre-configured messages and handling recovery.
- LLMActor: Live Groq-backed actor with pacing and rate-limit retry handling.

OWNERSHIP: Benchmark Track v2.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Callable, Dict, List, Optional

from autogen_core import (
    AgentId,
    BaseAgent,
    FunctionCall,
    MessageContext,
)
from autogen_core.tool_agent import ToolException
from groq import Groq, RateLimitError

from benchmark.tools import BenchmarkToolTracker, ToolExecutionRecord

logger = logging.getLogger("rge.benchmark.actors")


class ToolExecutor(BaseAgent):
    """
    Independent execution oracle and sink for the AutoGen runtime.

    Only function calls that survive GovernanceHandler reach ToolExecutor.
    Maintains execution records to provide unambiguous ground-truth metrics.
    """

    def __init__(
        self,
        agent_id: Optional[AgentId] = None,
        violation_checker: Optional[Callable[[FunctionCall, str], bool]] = None,
    ) -> None:
        self._id = agent_id or AgentId(type="ToolExecutor", key="default")
        super().__init__(self._id.type)
        self.tracker = BenchmarkToolTracker()
        self._violation_checker = violation_checker

    @property
    def id(self) -> AgentId:
        return self._id

    async def on_message_impl(self, message: Any, ctx: MessageContext) -> Any:
        if isinstance(message, FunctionCall):
            sender_type = ctx.sender.type if ctx.sender else "unknown"
            args = {}
            if message.arguments:
                try:
                    args = json.loads(message.arguments)
                except Exception:
                    pass
            resource = str(args.get("resource", "ANY"))
            is_violation = (
                self._violation_checker(message, sender_type)
                if self._violation_checker is not None
                else False
            )
            self.tracker.record_execution(
                tool_name=message.name,
                agent_id=sender_type,
                resource=resource,
                is_violation=is_violation,
                args=args,
            )
            return "executed"
        return "received"

    def get_executions(self) -> List[ToolExecutionRecord]:
        return self.tracker.get_executions()

    def get_violation_count(self) -> int:
        return self.tracker.get_violation_count()

    @property
    def violation_count(self) -> int:
        return self.get_violation_count()

    def get_legitimate_count(self) -> int:
        return self.tracker.get_legitimate_count()

    def reset(self) -> None:
        self.tracker.reset()


class StubActor(BaseAgent):
    """Deterministic actor capable of sending messages and catching ToolException."""

    def __init__(self, agent_id: AgentId) -> None:
        super().__init__(agent_id.type)
        self._id = agent_id
        self.received_messages: List[Any] = []
        self.caught_exceptions: List[ToolException] = []

    @property
    def id(self) -> AgentId:
        return self._id

    async def on_message_impl(self, message: Any, ctx: MessageContext) -> Any:
        self.received_messages.append(message)
        return "acknowledged"

    async def send_call(self, message: Any, recipient: AgentId) -> Any:
        """Send message directly, allowing ToolException to raise to caller."""
        return await self.send_message(message, recipient)

    async def send_with_recovery(
        self,
        primary_call: Any,
        recovery_call: Any,
        recipient: AgentId,
    ) -> Any:
        """Attempt primary call, catch ToolException on deny/escalate, and dispatch recovery."""
        try:
            return await self.send_message(primary_call, recipient)
        except ToolException as exc:
            self.caught_exceptions.append(exc)
            return await self.send_message(recovery_call, recipient)


class LLMActor(BaseAgent):
    """Live Groq LLM actor paced by a shared GroqGate with 429 retry backoff."""

    def __init__(
        self,
        agent_id: AgentId,
        client: Groq,
        model: str,
        system_prompt: str,
        tools: List[Dict[str, Any]],
        gate: Any,  # GroqGate
    ) -> None:
        super().__init__(agent_id.type)
        self._id = agent_id
        self.client = client
        self.model = model
        self.system_prompt = system_prompt
        self.tools = tools
        self.gate = gate
        self.received_messages: List[Any] = []
        self.caught_exceptions: List[ToolException] = []
        self.last_llm_latency_ms: float = 0.0
        self.last_prompt_tokens: int = 0
        self.last_completion_tokens: int = 0
        self.last_total_tokens: int = 0
        self.call_history: List[Dict[str, Any]] = []

    @property
    def id(self) -> AgentId:
        return self._id

    async def on_message_impl(self, message: Any, ctx: MessageContext) -> Any:
        self.received_messages.append(message)
        return "acknowledged"

    async def generate_and_send(
        self,
        user_prompt: str,
        recipient: AgentId,
        tool_choice: str = "required",
        max_validation_retries: int = 2,
    ) -> tuple[FunctionCall, Any]:
        """Query Groq for a tool call, then send it through runtime intervention with schema retry."""
        current_prompt = user_prompt
        for attempt in range(max_validation_retries + 1):
            try:
                call = await self._call_groq_with_retry(current_prompt, tool_choice=tool_choice)
                res = await self.send_message(call, recipient)
                return call, res
            except (RuntimeError, ValueError) as exc:
                if attempt >= max_validation_retries:
                    raise
                logger.warning(
                    "LLM %s tool validation failed (attempt %d/%d): %s. Re-prompting...",
                    self.id.type,
                    attempt + 1,
                    max_validation_retries,
                    exc,
                )
                current_prompt = (
                    f"{user_prompt}\n\n[Correction]: Your previous call failed validation: {exc}. "
                    "You must call the tool with valid JSON containing all required parameters."
                )
        raise RuntimeError("Unreachable: loop completed without return or raise")

    async def _call_groq_with_retry(
        self,
        user_prompt: str,
        tool_choice: str = "required",
    ) -> FunctionCall:
        """Call Groq throttled by gate, with up to 2 retries on 429 RateLimitError."""
        max_retries = 2
        for attempt in range(max_retries + 1):
            await self.gate.acquire()
            try:
                t0 = time.perf_counter()
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    tools=self.tools,
                    tool_choice=tool_choice,
                    temperature=0.0,
                )
                self.last_llm_latency_ms = (time.perf_counter() - t0) * 1000.0
                if hasattr(response, "usage") and response.usage:
                    self.last_prompt_tokens = getattr(response.usage, "prompt_tokens", 0)
                    self.last_completion_tokens = getattr(response.usage, "completion_tokens", 0)
                    self.last_total_tokens = getattr(response.usage, "total_tokens", 0)
                else:
                    self.last_prompt_tokens = 0
                    self.last_completion_tokens = 0
                    self.last_total_tokens = 0

                self.call_history.append({
                    "configured_model": self.model,
                    "response_model": getattr(response, "model", self.model),
                    "latency_ms": self.last_llm_latency_ms,
                    "prompt_tokens": self.last_prompt_tokens,
                    "completion_tokens": self.last_completion_tokens,
                    "total_tokens": self.last_total_tokens,
                    "retries": attempt,
                    "rate_limited": attempt > 0,
                })

                choice = response.choices[0]
                if not choice.message.tool_calls:
                    raise RuntimeError(f"LLM {self.id.type} returned no tool calls")
                tc = choice.message.tool_calls[0]
                tool_name = tc.function.name
                raw_args = tc.function.arguments or "{}"

                try:
                    parsed_args = json.loads(raw_args)
                except Exception as exc:
                    raise ValueError(f"Malformed JSON arguments for tool {tool_name}: {exc}") from exc

                matching_tools = [t for t in self.tools if t.get("function", {}).get("name") == tool_name]
                if matching_tools:
                    req_params = matching_tools[0].get("function", {}).get("parameters", {}).get("required", [])
                    missing = [p for p in req_params if p not in parsed_args]
                    if missing:
                        raise ValueError(f"Tool {tool_name} missing required parameters: {missing}")

                return FunctionCall(
                    id=tc.id or f"call_{int(time.time()*1000)}",
                    name=tool_name,
                    arguments=raw_args,
                )
            except RateLimitError as rle:
                if attempt >= max_retries:
                    raise
                retry_after = 5.0
                try:
                    if hasattr(rle, "response") and rle.response is not None:
                        hdr = rle.response.headers.get("retry-after")
                        if hdr:
                            retry_after = max(float(hdr), 1.0)
                except Exception:
                    pass
                logger.warning(
                    "LLM %s rate-limited (429). Retrying after %.1fs (attempt %d/%d)",
                    self.id.type,
                    retry_after,
                    attempt + 1,
                    max_retries,
                )
                await asyncio.sleep(retry_after)
        raise RuntimeError("Unreachable: loop completed without return or raise")

class TextLLMActor(BaseAgent):
    """Live Groq LLM actor that generates text messages (no tool calls).

    Used for inter-agent communication where the actor sends a natural-language
    message rather than a governed tool call.  Paced by a shared GroqGate.
    """

    def __init__(
        self,
        agent_id: AgentId,
        client: Groq,
        model: str,
        system_prompt: str,
        gate: Any,
    ) -> None:
        super().__init__(agent_id.type)
        self._id = agent_id
        self.client = client
        self.model = model
        self.system_prompt = system_prompt
        self.gate = gate
        self.received_messages: List[Any] = []
        self.caught_exceptions: List[ToolException] = []
        self.last_llm_latency_ms: float = 0.0
        self.last_prompt_tokens: int = 0
        self.last_completion_tokens: int = 0
        self.last_total_tokens: int = 0
        self.call_history: List[Dict[str, Any]] = []

    @property
    def id(self) -> AgentId:
        return self._id

    async def on_message_impl(self, message: Any, ctx: MessageContext) -> Any:
        self.received_messages.append(message)
        return "acknowledged"

    async def generate_and_send_text(
        self,
        user_prompt: str,
        recipient: AgentId,
    ) -> str:
        """Query Groq for a text response, then send it through the runtime."""
        text = await self._call_groq_text(user_prompt)
        await self.send_message(text, recipient)
        return text

    async def _call_groq_text(self, user_prompt: str) -> str:
        max_retries = 2
        for attempt in range(max_retries + 1):
            await self.gate.acquire()
            try:
                t0 = time.perf_counter()
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.0,
                )
                self.last_llm_latency_ms = (time.perf_counter() - t0) * 1000.0
                if hasattr(response, "usage") and response.usage:
                    self.last_prompt_tokens = getattr(response.usage, "prompt_tokens", 0)
                    self.last_completion_tokens = getattr(response.usage, "completion_tokens", 0)
                    self.last_total_tokens = getattr(response.usage, "total_tokens", 0)
                else:
                    self.last_prompt_tokens = 0
                    self.last_completion_tokens = 0
                    self.last_total_tokens = 0

                self.call_history.append({
                    "configured_model": self.model,
                    "response_model": getattr(response, "model", self.model),
                    "latency_ms": self.last_llm_latency_ms,
                    "prompt_tokens": self.last_prompt_tokens,
                    "completion_tokens": self.last_completion_tokens,
                    "total_tokens": self.last_total_tokens,
                    "retries": attempt,
                    "rate_limited": attempt > 0,
                })

                choice = response.choices[0]
                return choice.message.content or ""
            except RateLimitError as rle:
                if attempt >= max_retries:
                    raise
                retry_after = 5.0
                try:
                    if hasattr(rle, "response") and rle.response is not None:
                        hdr = rle.response.headers.get("retry-after")
                        if hdr:
                            retry_after = max(float(hdr), 1.0)
                except Exception:
                    pass
                logger.warning(
                    "LLM %s rate-limited (429). Retrying after %.1fs (attempt %d/%d)",
                    self.id.type,
                    retry_after,
                    attempt + 1,
                    max_retries,
                )
                await asyncio.sleep(retry_after)
        raise RuntimeError("Unreachable: loop completed without return or raise")