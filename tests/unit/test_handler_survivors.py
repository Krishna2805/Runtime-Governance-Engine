from __future__ import annotations

import datetime
import json
import logging
from unittest.mock import MagicMock

import pytest
from autogen_core import AgentId, FunctionCall, MessageContext
from autogen_core.tool_agent import ToolException

from agsl.engine import PolicyEngine
from agsl.parser import parse_policy
from governance.handler import GovernanceHandler, _extract_agent_id, _extract_resource


def test_kill_mut_006():
    with pytest.raises(ValueError, match=r"Resource key 'resource' must be a string, got list"):
        _extract_resource('{"resource": [1, 2]}')


def test_kill_mut_010():
    resolver = MagicMock(return_value="ResolvedRes")
    res = _extract_resource("{}", action="", resolver=resolver)
    assert res == "ANY"
    resolver.assert_not_called()


@pytest.mark.asyncio
async def test_kill_mut_011():
    policy = parse_policy("RULE T1: DevAgent can deploy ON Prod -> allow WHEN TIME AFTER 08:00;")
    engine = PolicyEngine(policy)
    naive_time = datetime.datetime(2026, 6, 15, 10, 0)
    handler = GovernanceHandler(engine, time_provider=lambda: naive_time)

    ctx = MessageContext(
        sender=AgentId(type="DevAgent", key="k"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=MagicMock(),
        message_id="msg-1",
    )
    msg = FunctionCall(id="c1", name="deploy", arguments='{"resource": "Prod"}')
    sink = AgentId(type="sink", key="s")
    res = await handler.on_send(msg, message_context=ctx, recipient=sink)
    assert res == msg

    strict_handler = GovernanceHandler(engine, time_provider=lambda: naive_time, strict_utc=True)
    with pytest.raises(ToolException):
        await strict_handler.on_send(msg, message_context=ctx, recipient=sink)


def test_kill_mut_019():
    resolver = MagicMock(return_value="ResolvedRes")
    res = _extract_resource("", action="", resolver=resolver)
    assert res == "ANY"
    resolver.assert_not_called()


def test_kill_mut_020():
    resolver = MagicMock(return_value="ResolvedRes")
    res = _extract_resource("{}", action="", is_governed=False, resolver=resolver)
    assert res == "ANY"
    resolver.assert_not_called()


def test_kill_mut_024():
    res = _extract_resource("{}", action="getClaim", resolver=lambda a: "Claim999")
    assert res == "Claim999"


def test_kill_mut_025():
    res = _extract_resource("{}", action="getClaim", resolver=lambda a: "SpecificTarget")
    assert res == "SpecificTarget"


def test_kill_mut_027():
    ctx = MessageContext(
        sender=AgentId(type="unknown", key="k"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=MagicMock(),
        message_id="msg-unk",
    )
    with pytest.raises(
        ValueError,
        match=r"Unidentified sender: 'unknown'\. Anonymous and 'unknown' callers fail closed\.",
    ):
        _extract_agent_id(ctx)


def test_kill_mut_031():
    res = _extract_resource("{}", action="act", is_governed=False, resolver=lambda a: "UngovRes")
    assert res == "UngovRes"


def test_kill_mut_032():
    res = _extract_resource("{}", action="act", is_governed=False, resolver=lambda a: "SafeRes")
    assert res == "SafeRes"


def test_kill_mut_037():
    res = _extract_resource("{}", action="act", resolver=lambda a: None)
    assert res == "ANY"


@pytest.mark.asyncio
async def test_kill_mut_041():
    handler = GovernanceHandler(PolicyEngine([]), resource_default_resolver=lambda a: "   ")
    ctx = MessageContext(
        sender=None,
        topic_id=None,
        is_rpc=True,
        cancellation_token=MagicMock(),
        message_id="m",
    )
    msg = FunctionCall(id="c", name="act", arguments="{}")
    sink = AgentId(type="sink", key="s")
    with pytest.raises(ToolException):
        await handler.on_send(msg, message_context=ctx, recipient=sink)
    assert handler.last_query.action == "act"
    assert handler.last_query.resource == "ANY"


def test_kill_mut_045():
    res = _extract_resource("{}", action="act", is_governed=False, resolver=lambda a: None)
    assert res == "ANY"


@pytest.mark.asyncio
async def test_kill_mut_049():
    class StubEngineNoGoverns:
        def check(self, q):
            from shared.models import PolicyDecision

            return PolicyDecision(decision="allow", policy_ids=[])

    handler = GovernanceHandler(StubEngineNoGoverns())
    ctx = MessageContext(
        sender=AgentId(type="DevAgent", key="k"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=MagicMock(),
        message_id="msg-bad",
    )
    msg = FunctionCall(id="c-mal", name="act", arguments='{"resource": unquoted}')
    sink = AgentId(type="sink", key="s")
    with pytest.raises(ToolException):
        await handler.on_send(msg, message_context=ctx, recipient=sink)


def test_kill_mut_050():
    res = _extract_resource(
        '{"server": "prod-01", "other": "x"}',
        action="deploy",
        is_governed=False,
        resource_keys={"deploy": ("server",)},
    )
    assert res == "prod-01"


@pytest.mark.asyncio
async def test_kill_mut_054(caplog):
    handler = GovernanceHandler(PolicyEngine([]))
    ctx = MessageContext(sender=None, topic_id=None, is_rpc=True, cancellation_token=MagicMock(), message_id="m")
    msg = FunctionCall(id="c", name="act", arguments="{}")
    sink = AgentId(type="sink", key="s")
    with caplog.at_level(logging.ERROR):
        with pytest.raises(ToolException):
            await handler.on_send(msg, message_context=ctx, recipient=sink)
    record = next(r for r in caplog.records if "Governance evaluation failed" in r.message)
    assert bool(record.exc_info)


@pytest.mark.asyncio
async def test_kill_mut_056(caplog):
    policy = parse_policy("RULE R1: DevAgent can act ON ANY -> allow;")
    handler = GovernanceHandler(PolicyEngine(policy))
    ctx = MessageContext(
        sender=AgentId(type="DevAgent", key="k"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=MagicMock(),
        message_id="m",
    )
    msg = FunctionCall(id="c", name="act", arguments="{}")
    sink = AgentId(type="sink", key="s")
    handler._state = MagicMock()
    handler._state.increment_action.side_effect = RuntimeError("State crashed")
    with caplog.at_level(logging.ERROR):
        with pytest.raises(ToolException):
            await handler.on_send(msg, message_context=ctx, recipient=sink)
    record = next(r for r in caplog.records if "Governance enforcement failed" in r.message)
    assert bool(record.exc_info)


def test_kill_mut_059():
    res = _extract_resource('{"resource": ""}', action="deploy", is_governed=False)
    assert res == "ANY"


@pytest.mark.asyncio
async def test_kill_mut_060():
    policy = parse_policy("RULE R1: DevAgent can deploy ON ANY -> allow;")
    handler = GovernanceHandler(
        PolicyEngine(policy),
        resource_keys={"deploy": ("custom_node",)},
    )
    ctx = MessageContext(sender=None, topic_id=None, is_rpc=True, cancellation_token=MagicMock(), message_id="m")
    msg = FunctionCall(id="c", name="deploy", arguments='{"custom_node": "node-42"}')
    sink = AgentId(type="sink", key="s")
    with pytest.raises(ToolException):
        await handler.on_send(msg, message_context=ctx, recipient=sink)
    assert handler.last_query.action == "deploy"
    assert handler.last_query.resource == "node-42"


@pytest.mark.asyncio
async def test_kill_mut_061(caplog):
    policy = parse_policy("RULE R1: DevAgent can act ON ANY -> allow;")

    def failing_listener(event):
        raise ValueError("Listener exploded")

    handler = GovernanceHandler(PolicyEngine(policy), event_listener=failing_listener)
    ctx = MessageContext(
        sender=AgentId(type="DevAgent", key="k"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=MagicMock(),
        message_id="m",
    )
    msg = FunctionCall(id="c", name="act", arguments="{}")
    sink = AgentId(type="sink", key="s")
    with caplog.at_level(logging.WARNING):
        await handler.on_send(msg, message_context=ctx, recipient=sink)
    record = next(r for r in caplog.records if "GovernanceHandler event_listener failed" in r.message)
    assert bool(record.exc_info)


def test_kill_mut_036_conflicting_aliases_are_rejected_whatever_they_name():
    """Two different resource names are rejected even if no rule covers either of them.

    MUT-HANDLER-036 rejects only three or more names and picks one of two from a set. Which one
    depends on Python's hash seed, so a test that also has a rule for one of the names catches
    the mutant only some of the time.
    """
    with pytest.raises(ValueError, match="Ambiguous resource"):
        _extract_resource('{"resource": "Prod", "target": "Staging"}')
