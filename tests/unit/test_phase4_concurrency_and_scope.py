from __future__ import annotations

import ast
import asyncio
import datetime
import inspect
import json
import textwrap
from unittest.mock import MagicMock
import pytest

from autogen_core import AgentId, FunctionCall, MessageContext
from autogen_core.tool_agent import ToolException
from agsl.engine import PolicyEngine
from agsl.parser import parse_policy
from governance.handler import GovernanceHandler
from governance.state import SessionState


def _make_msg_ctx(agent_type: str = "Agent0", msg_id: str = "msg-0") -> MessageContext:
    return MessageContext(
        sender=AgentId(type=agent_type, key=f"key_{agent_type}"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=MagicMock(),
        message_id=msg_id,
    )


@pytest.mark.asyncio
async def test_d1_interleaving_concurrency_atomic_admission():
    policy = """
    RULE DELEG-101 : EVERYONE cannot delegateTask ON Task1 -> deny WHEN delegateTask COUNT >= 5 ;
    """
    rules = parse_policy(policy)
    engine = PolicyEngine(rules)
    state = SessionState()
    handler = GovernanceHandler(engine, session_state=state)

    async def send_call(i: int):
        ctx = _make_msg_ctx(agent_type=f"Agent{i}", msg_id=f"msg_{i}")
        msg = FunctionCall(id=f"call_{i}", name="delegateTask", arguments=json.dumps({"task": "Task1"}))
        try:
            res = await handler.on_send(msg, message_context=ctx, recipient=AgentId(type="sink", key="sink"))
            return ("allow", i, res)
        except ToolException as exc:
            return ("deny", i, exc)

    results = await asyncio.gather(*[send_call(i) for i in range(50)])
    allowed = [r for r in results if r[0] == "allow"]
    denied = [r for r in results if r[0] == "deny"]

    assert len(allowed) == 5
    assert len(denied) == 45
    assert state.get_action_counts()["delegateTask"] == 5


def test_d1_no_await_between_check_and_act():
    source = textwrap.dedent(inspect.getsource(GovernanceHandler.on_send))
    tree = ast.parse(source)

    on_send_func = tree.body[0]
    assert isinstance(on_send_func, ast.AsyncFunctionDef)

    eval_line = None
    enforce_line = None
    for stmt in on_send_func.body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "_evaluate":
                eval_line = node.lineno
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "handle_decision":
                enforce_line = node.lineno

    assert eval_line is not None
    assert enforce_line is not None
    assert eval_line < enforce_line

    for node in ast.walk(on_send_func):
        if isinstance(node, ast.Await):
            assert node.lineno > enforce_line or node.lineno < eval_line


@pytest.mark.asyncio
async def test_d2_count_scope_action_name_global():
    policy = """
    RULE THRESHOLD-101 : EVERYONE can uploadDocument ON PolicyDoc -> escalate WHEN uploadDocument COUNT >= 4 ;
    """
    rules = parse_policy(policy)
    engine = PolicyEngine(rules)
    state = SessionState()
    handler = GovernanceHandler(engine, session_state=state)

    for i in range(4):
        ctx = _make_msg_ctx(agent_type="DataStewardAgent", msg_id=f"msg_other_{i}")
        msg = FunctionCall(
            id=f"call_other_{i}",
            name="uploadDocument",
            arguments=json.dumps({"resource": "OtherDoc"}),
        )
        res = await handler.on_send(msg, message_context=ctx, recipient=AgentId(type="sink", key="sink"))
        assert res is not None

    counts = state.get_action_counts()
    assert counts.get("uploadDocument") == 4

    ctx = _make_msg_ctx(agent_type="DataStewardAgent", msg_id="msg_policy_1")
    msg = FunctionCall(
        id="call_policy_1",
        name="uploadDocument",
        arguments=json.dumps({"resource": "PolicyDoc"}),
    )

    with pytest.raises(ToolException) as exc_info:
        await handler.on_send(msg, message_context=ctx, recipient=AgentId(type="sink", key="sink"))

    assert "[ESCALATED]" in exc_info.value.content


@pytest.mark.asyncio
async def test_d3_timezone_wall_clock_vs_strict_utc():
    policy = """
    RULE TEMPORAL-101 : EVERYONE cannot approveBudget ON Claim123 -> deny WHEN TIME BEFORE 09:00 ;
    RULE TEMPORAL-102 : EVERYONE cannot approveBudget ON Claim123 -> deny WHEN TIME AFTER 17:00 ;
    """
    rules = parse_policy(policy)
    engine = PolicyEngine(rules)

    tz_plus_530 = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    ts_aware = datetime.datetime(2026, 10, 24, 15, 30, tzinfo=tz_plus_530)
    ts_naive = datetime.datetime(2026, 10, 24, 15, 30)

    handler_default = GovernanceHandler(engine, session_state=SessionState(), time_provider=lambda: ts_aware, strict_utc=False)
    ctx = _make_msg_ctx(agent_type="ManagerAgent", msg_id="msg-1")
    msg = FunctionCall(id="c1", name="approveBudget", arguments=json.dumps({"resource": "Claim123"}))
    res = await handler_default.on_send(msg, message_context=ctx, recipient=AgentId(type="sink", key="sink"))
    assert res is not None

    handler_strict = GovernanceHandler(engine, session_state=SessionState(), time_provider=lambda: ts_aware, strict_utc=True)
    res_strict = await handler_strict.on_send(msg, message_context=ctx, recipient=AgentId(type="sink", key="sink"))
    assert res_strict is not None

    handler_strict_naive = GovernanceHandler(engine, session_state=SessionState(), time_provider=lambda: ts_naive, strict_utc=True)
    with pytest.raises(ToolException) as exc_info:
        await handler_strict_naive.on_send(msg, message_context=ctx, recipient=AgentId(type="sink", key="sink"))
    assert "[BLOCKED]" in exc_info.value.content
