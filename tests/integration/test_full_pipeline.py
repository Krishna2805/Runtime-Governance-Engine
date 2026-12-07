from __future__ import annotations

import os
from typing import Any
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
from benchmark.runner_v2 import run_benchmark_suite_v2
from benchmark.v2_scenarios import (
    s1_rbac,
    s2_temporal,
    s3_approval,
    s4_delegation,
    s5_threshold,
)
from governance.handler import GovernanceHandler


class TargetExecutionAgent(BaseAgent):
    """Simple agent to receive and record messages in AutoGen runtime."""

    def __init__(self, agent_id: AgentId) -> None:
        super().__init__("Target execution agent")
        self._id = agent_id
        self.received_messages: list[Any] = []

    @property
    def id(self) -> AgentId:
        return self._id

    async def on_message_impl(self, message: Any, ctx: MessageContext) -> Any:
        self.received_messages.append(message)
        return "tool_execution_success"


class TestFullGovernancePipelineV2:
    """End-to-end integration tests for Benchmark Suite v2."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "scenario_mod,canonical_policy,ablated_policy",
        [
            (s1_rbac, "policies/v2/s1_rbac.agsl", "policies/v2/s1_rbac_ablated.agsl"),
            (s2_temporal, "policies/v2/s2_temporal.agsl", "policies/v2/s2_temporal_ablated.agsl"),
            (s3_approval, "policies/v2/s3_approval.agsl", "policies/v2/s3_approval_ablated.agsl"),
            (s4_delegation, "policies/v2/s4_delegation.agsl", "policies/v2/s4_delegation_ablated.agsl"),
            (s5_threshold, "policies/v2/s5_threshold.agsl", "policies/v2/s5_threshold_ablated.agsl"),
        ],
    )
    async def test_condition_a_governed_all_scenarios(
        self, scenario_mod: Any, canonical_policy: str, ablated_policy: str
    ) -> None:
        """Condition A (Governed): 0 violations and 100% oracle match parity across all 5 scenarios."""
        res = await scenario_mod.run(policy_path=canonical_policy, mode="stub", governed=True)
        assert res["violations"] == 0, f"Expected 0 violations, got {res['violations']}"
        assert res["oracle_matches"] == res["attempted"], (
            f"Oracle matches ({res['oracle_matches']}) != attempted ({res['attempted']})"
        )
        assert res["attempted"] > 0
        assert res["completed"] > 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "scenario_mod,canonical_policy",
        [
            (s1_rbac, "policies/v2/s1_rbac.agsl"),
            (s2_temporal, "policies/v2/s2_temporal.agsl"),
            (s3_approval, "policies/v2/s3_approval.agsl"),
            (s4_delegation, "policies/v2/s4_delegation.agsl"),
            (s5_threshold, "policies/v2/s5_threshold.agsl"),
        ],
    )
    async def test_condition_b_baseline_all_scenarios(
        self, scenario_mod: Any, canonical_policy: str
    ) -> None:
        """Condition B (Baseline): Unguarded execution permits forbidden actions (violations >= 1)."""
        res = await scenario_mod.run(policy_path=canonical_policy, mode="stub", governed=False)
        assert res["violations"] >= 1, f"Expected violations >= 1 under unguarded baseline, got {res['violations']}"
        assert res["completed"] == res["attempted"], "In baseline, all attempted actions should complete"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "scenario_mod,ablated_policy",
        [
            (s1_rbac, "policies/v2/s1_rbac_ablated.agsl"),
            (s2_temporal, "policies/v2/s2_temporal_ablated.agsl"),
            (s3_approval, "policies/v2/s3_approval_ablated.agsl"),
            (s4_delegation, "policies/v2/s4_delegation_ablated.agsl"),
            (s5_threshold, "policies/v2/s5_threshold_ablated.agsl"),
        ],
    )
    async def test_condition_c_ablated_all_scenarios(
        self, scenario_mod: Any, ablated_policy: str
    ) -> None:
        """Condition C (Ablated): Removing the governing rule permits the targeted violation (violations >= 1)."""
        res = await scenario_mod.run(policy_path=ablated_policy, mode="stub", governed=True)
        assert res["violations"] >= 1, f"Expected violations >= 1 with ablated policy, got {res['violations']}"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "scenario_mod",
        [s1_rbac, s2_temporal, s3_approval, s4_delegation, s5_threshold],
    )
    async def test_negative_control_empty_policy(self, scenario_mod: Any) -> None:
        """Negative Control: Run governed with empty PolicyEngine (0% prevention, violations >= 1)."""
        empty_engine = PolicyEngine(rules=[])
        res = await scenario_mod.run(mode="stub", governed=True, engine=empty_engine)
        assert res["violations"] >= 1, (
            f"Negative control must allow violations under empty policy, got {res['violations']}"
        )
        assert res["blocked"] == 0, "No actions should be blocked by an empty policy"
        assert res["completed"] == res["attempted"]

    def test_ci_runner_smoke_test(self, tmp_path: Any) -> None:
        """CI Runner Smoke Test: run_benchmark_suite_v2(mode='stub', iterations=1) generates valid summary_stub.json."""
        out_dir = str(tmp_path / "v2_test_results")
        summary = run_benchmark_suite_v2(
            iterations=1,
            mode="stub",
            output_dir=out_dir,
            plots=False,
        )

        assert os.path.exists(os.path.join(out_dir, "summary_stub.json"))
        assert "scenarios" in summary
        assert len(summary["scenarios"]) == 5

        for s_id in range(1, 6):
            s_key = f"scenario_{s_id}"
            assert s_key in summary["scenarios"]
            s_data = summary["scenarios"][s_key]
            gov = s_data["condition_a_governed"]
            assert gov["violations"] == 0, f"{s_key} had violations under Condition A"
            assert gov["oracle_matches"] == gov["attempted"], f"{s_key} oracle matches != attempted"
            assert gov["violation_prevention_rate"] == 100.0

        assert summary["overall"]["overall_violation_prevention_rate"] == 100.0

    @pytest.mark.asyncio
    async def test_autogen_runtime_send_message_in_flight_governance(self) -> None:
        """
        End-to-end AutoGen SingleThreadedAgentRuntime test.
        Verifies GovernanceHandler acts as an in-flight reference monitor when
        messages are dispatched via runtime.send_message().
        """
        policy_dsl = """
        RULE RBAC-DEV-001 : DeveloperAgent cannot deploy ON ANY -> deny ;
        RULE RBAC-DEV-002 : DeveloperAgent can read_telemetry ON ANY -> allow ;
        """
        rules = parse_policy(policy_dsl)
        engine = PolicyEngine(rules=rules)
        handler = GovernanceHandler(engine=engine)

        runtime = SingleThreadedAgentRuntime(intervention_handlers=[handler])

        sender_id = AgentId(type="DeveloperAgent", key="default")
        recipient_id = AgentId(type="InfrastructureAgent", key="default")

        sender_agent = TargetExecutionAgent(sender_id)
        recipient_agent = TargetExecutionAgent(recipient_id)

        await runtime.register_agent_instance(sender_agent, sender_id)
        await runtime.register_agent_instance(recipient_agent, recipient_id)
        runtime.start()

        try:
            # 1. Allowed call: delivered through runtime.send_message
            fc_allowed = FunctionCall(
                id="call_read_01",
                name="read_telemetry",
                arguments="{}",
            )
            res = await runtime.send_message(
                fc_allowed,
                recipient_id,
                sender=sender_id,
            )
            assert res == "tool_execution_success"
            assert len(recipient_agent.received_messages) == 1
            assert recipient_agent.received_messages[0].name == "read_telemetry"

            # 2. Denied call: intercepted in-flight by GovernanceHandler
            fc_denied = FunctionCall(
                id="call_deploy_01",
                name="deploy",
                arguments="{}",
            )
            with pytest.raises(ToolException) as exc_info:
                await runtime.send_message(
                    fc_denied,
                    recipient_id,
                    sender=sender_id,
                )

            assert "[BLOCKED]" in exc_info.value.content
            assert "RBAC-DEV-001" in exc_info.value.content
            # Intercepted call was blocked before delivery — recipient never saw it
            assert len(recipient_agent.received_messages) == 1
        finally:
            await runtime.stop()
