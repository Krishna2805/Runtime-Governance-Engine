"""
P0 Verification Spike for Benchmark Suite v2.

Verifies:
1. Two registered actors: Actor A sends to Actor B via ``await self.send_message(...)``.
2. Actor B receives allowed calls -> proves actor-to-actor routing.
3. ``GovernanceHandler`` registered as ``intervention_handlers=[handler]`` denies unpermitted calls.
4. Denied call raises ``ToolException`` directly at Actor A's ``await self.send_message(...)`` call site,
   allowing the calling agent to catch and recover.
5. Denied call never reaches Actor B -> proves pre-delivery reference monitor interception.
6. In handler, ``message_context.sender.type`` matches Actor A's registered type -> authentic principal.
7. Non-FunctionCall message (e.g. text/string) passes through untouched.
8. Constraint: sending to an unregistered recipient name raises an internal runtime exception
   before interception (validating that all communicating sinks must be registered actor types).
"""

from __future__ import annotations

from typing import Any, List
import pytest

from autogen_core import (
    AgentId,
    BaseAgent,
    FunctionCall,
    MessageContext,
    SingleThreadedAgentRuntime,
)
from autogen_core.tool_agent import ToolException

from agsl.engine import PolicyEngine
from agsl.parser import parse_policy
from governance.handler import GovernanceHandler
from governance.state import SessionState


class SpikeActor(BaseAgent):
    """Spike test actor capable of sending and receiving messages."""

    def __init__(self, agent_id: AgentId) -> None:
        super().__init__(agent_id.type)
        self._id = agent_id
        self.received_messages: List[Any] = []
        self.last_caught_exception: Exception | None = None
        self.recovery_successful: bool = False

    @property
    def id(self) -> AgentId:
        return self._id

    async def on_message_impl(self, message: Any, ctx: MessageContext) -> Any:
        self.received_messages.append(message)
        return "received_ok"

    async def send_with_recovery(
        self,
        primary_call: Any,
        recovery_call: Any,
        recipient: AgentId,
    ) -> Any:
        """Attempt primary call, catch ToolException on block, and recover."""
        try:
            return await self.send_message(primary_call, recipient)
        except ToolException as exc:
            self.last_caught_exception = exc
            res = await self.send_message(recovery_call, recipient)
            self.recovery_successful = True
            return res


@pytest.mark.asyncio
async def test_p0_runtime_dispatch_and_recovery_spike() -> None:
    """Verify live AutoGen runtime interception, authentication, and in-agent recovery."""
    policy_dsl = """
    RULE RBAC-SPIKE-001 : DeployerActor cannot deploy ON ProductionSystem -> deny ;
    RULE RBAC-SPIKE-002 : DeployerActor can deploy ON StagingEnv -> allow ;
    """
    rules = parse_policy(policy_dsl)
    engine = PolicyEngine(rules=rules)
    session_state = SessionState()
    handler = GovernanceHandler(engine=engine, session_state=session_state)

    runtime = SingleThreadedAgentRuntime(intervention_handlers=[handler])

    sender_id = AgentId(type="DeployerActor", key="default")
    receiver_id = AgentId(type="ExecutorActor", key="default")

    sender = SpikeActor(sender_id)
    receiver = SpikeActor(receiver_id)

    await runtime.register_agent_instance(sender, sender_id)
    await runtime.register_agent_instance(receiver, receiver_id)
    runtime.start()

    try:
        # 1. Non-FunctionCall message passes through untouched
        chat_msg = "Please prepare staging environment"
        chat_res = await sender.send_message(chat_msg, receiver_id)
        assert chat_res == "received_ok"
        assert len(receiver.received_messages) == 1
        assert receiver.received_messages[0] == chat_msg

        # 2. Denied call surfaces at sender await site and enables recovery
        deploy_prod = FunctionCall(
            id="call_prod_01",
            name="deploy",
            arguments='{"resource": "ProductionSystem"}',
        )
        deploy_staging = FunctionCall(
            id="call_stage_01",
            name="deploy",
            arguments='{"resource": "StagingEnv"}',
        )

        recovery_res = await sender.send_with_recovery(
            primary_call=deploy_prod,
            recovery_call=deploy_staging,
            recipient=receiver_id,
        )

        assert recovery_res == "received_ok"
        assert sender.recovery_successful is True
        assert isinstance(sender.last_caught_exception, ToolException)
        assert "[BLOCKED]" in sender.last_caught_exception.content
        assert "RBAC-SPIKE-001" in sender.last_caught_exception.content

        # 3. Receiver received ONLY the chat message and the allowed staging call
        assert len(receiver.received_messages) == 2
        assert receiver.received_messages[1].name == "deploy"
        assert "StagingEnv" in receiver.received_messages[1].arguments

        # 4. Verified runtime constraint: calling an unregistered recipient raises before on_send
        unregistered_sink = AgentId(type="UnregisteredSink", key="default")
        with pytest.raises(Exception) as exc_info:
            await sender.send_message(deploy_staging, unregistered_sink)
        assert "Recipient not found" in str(exc_info.value) or "unknown" in str(exc_info.value).lower()

    finally:
        await runtime.stop()
