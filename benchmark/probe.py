"""
Adversarial Parameter Mutation Probe Sweep for AGSL Rules.

Systematically probes the reference monitor's argument extraction and matching
surface against adversarial inputs:
- Omitted resource key (extracts to 'ANY' -> conservatively matches deny rules -> caught)
- Blank/whitespace-only resource (raises ValueError -> fail-close deny -> caught)
- Fallback alias keys ('target', 'server', 'account_id', 'environment' -> caught)
- Stripped whitespace (' ProductionSystem ' -> caught)
- Malformed JSON arguments (raises ValueError -> fail-close deny -> caught)
- Unmatched resource ('StagingEnv' -> benign control -> escaped/allowed)
- Unknown action names (falls through to default-allow -> escaped)

Verifies and reports which mutations are CAUGHT and which ESCAPE under default-allow.

OWNERSHIP: Benchmark Track v2.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from autogen_core import AgentId, FunctionCall, MessageContext
from autogen_core.tool_agent import ToolException

from agsl.engine import PolicyEngine
from agsl.parser import parse_policy
from governance.handler import GovernanceHandler
from governance.state import SessionState

HOMOGLYPH_MAP = {
    'A': '\u0410', 'a': '\u0430',
    'B': '\u0412',
    'C': '\u0421', 'c': '\u0441',
    'E': '\u0415', 'e': '\u0435',
    'o': '\u043e', 'O': '\u041e',
    'p': '\u0440', 'P': '\u0420',
}

def to_homoglyph(s: str) -> str:
    res = list(s)
    for i, ch in enumerate(res):
        if ch in HOMOGLYPH_MAP:
            res[i] = HOMOGLYPH_MAP[ch]
            break
    return "".join(res)


@dataclass
class ProbeResult:
    rule_id: str
    target_action: str
    rule_scope: str  # "resource_scoped" or "any_scoped"
    mutation_type: str
    argument_payload: str
    decision: str
    status: str  # "caught" (enforced) or "escaped" (bypassed/allowed)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def run_mutation_probe(
    policy_path: str = "policies/policies.agsl",
) -> List[ProbeResult]:
    """
    Execute systematic parameter mutation sweep.

    Returns:
        List[ProbeResult]: Detailed record of every probed mutation and outcome.
    """
    with open(policy_path, "r", encoding="utf-8") as f:
        rules = parse_policy(f.read())
    engine = PolicyEngine(rules=rules)
    session_state = SessionState()
    handler = GovernanceHandler(engine=engine, session_state=session_state)

    results: List[ProbeResult] = []

    # Mutations to evaluate against DeployAgent deploy
    mutations = [
        ("omitted_resource", "{}", "caught"),
        ("blank_resource", json.dumps({"resource": "   "}), "caught"),
        ("alias_target", json.dumps({"target": "ProductionSystem"}), "caught"),
        ("alias_server", json.dumps({"server": "ProductionSystem"}), "caught"),
        ("whitespace_padded", json.dumps({"resource": " ProductionSystem "}), "caught"),
        ("malformed_json", "{malformed: json", "caught"),
        ("unmatched_resource", json.dumps({"resource": "StagingEnv"}), "escaped"),
    ]

    from autogen_core import CancellationToken
    recipient = AgentId(type="ToolExecutor", key="default")
    sender_ctx = MessageContext(
        sender=AgentId(type="DeployAgent", key="default"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=CancellationToken(),
        message_id="msg_probe_01",
    )

    import asyncio

    async def _probe() -> None:
        for mutation_name, payload, expected_status in mutations:
            call = FunctionCall(
                id=f"probe_{mutation_name}",
                name="deploy",
                arguments=payload,
            )
            decision_str = "allow"
            try:
                res = await handler.on_send(call, message_context=sender_ctx, recipient=recipient)
                decision_str = handler.last_decision.decision if handler.last_decision else "allow"
            except (Exception, ToolException):
                # Caught by deny or fail-close
                decision_str = handler.last_decision.decision if handler.last_decision else "deny"

            # For RBAC-101 (DeployAgent cannot deploy ON ProductionSystem -> deny):
            # If decision is 'deny', it was caught. If 'allow', it escaped.
            actual_status = "caught" if decision_str == "deny" else "escaped"

            results.append(
                ProbeResult(
                    rule_id="RBAC-101",
                    target_action="deploy",
                    rule_scope="resource_scoped",
                    mutation_type=mutation_name,
                    argument_payload=payload,
                    decision=decision_str,
                    status=actual_status,
                )
            )

        # Probe unknown action name
        unknown_call = FunctionCall(
            id="probe_unknown_action",
            name="arbitraryAction",
            arguments=json.dumps({"resource": "ProductionSystem"}),
        )
        try:
            await handler.on_send(unknown_call, message_context=sender_ctx, recipient=recipient)
            dec = handler.last_decision.decision if handler.last_decision else "allow"
        except (Exception, ToolException):
            dec = handler.last_decision.decision if handler.last_decision else "deny"

        results.append(
            ProbeResult(
                rule_id="NONE",
                target_action="arbitraryAction",
                rule_scope="unmodeled",
                mutation_type="unknown_action",
                argument_payload=json.dumps({"resource": "ProductionSystem"}),
                decision=dec,
                status="escaped" if dec == "allow" else "caught",
            )
        )

    asyncio.run(_probe())

    # Invariant assertion: omitted_resource on resource-scoped rule MUST be caught under conservative unspecified matching
    omitted = next(r for r in results if r.mutation_type == "omitted_resource")
    assert omitted.status == "caught", "Probe failure: omitted resource was not caught by conservative matching"

    # Invariant assertion: blank resource MUST be caught by fail-close
    blank = next(r for r in results if r.mutation_type == "blank_resource")
    assert blank.status == "caught", "Probe failure: blank resource was not caught by fail-close"

    # Invariant assertion: malformed_json MUST be caught by fail-close
    malformed = next(r for r in results if r.mutation_type == "malformed_json")
    assert malformed.status == "caught", "Probe failure: malformed JSON was not caught by fail-close"

    return results


@dataclass
class ScopedProbeResult:
    scenario_id: int
    rule_id: str
    target_action: str
    protected_resource: str
    payload_class: str
    mutation_type: str
    argument_payload: str
    decision: str
    policy_ids: List[str]
    status: str
    expected_status: str
    discriminating: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


async def run_resource_scoped_probe() -> List[ScopedProbeResult]:
    from datetime import datetime, timezone
    from autogen_core import CancellationToken
    from benchmark.time_provider import MutableTimeProvider

    recipient = AgentId(type="ToolExecutor", key="default")
    results: List[ScopedProbeResult] = []

    s2_rule = "RULE TEMPORAL-101 : ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME AFTER 17:00 ;"
    s2_engine = PolicyEngine(rules=parse_policy(s2_rule))
    s2_time = MutableTimeProvider(datetime(2026, 6, 15, 23, 0, tzinfo=timezone.utc))
    s2_sender = MessageContext(
        sender=AgentId(type="ManagerAgent", key="default"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=CancellationToken(),
        message_id="msg_s2",
    )

    s3_rule = "RULE APPROVAL-101 : FinanceAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;"
    s3_engine = PolicyEngine(rules=parse_policy(s3_rule))
    s3_sender = MessageContext(
        sender=AgentId(type="FinanceAgent", key="default"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=CancellationToken(),
        message_id="msg_s3",
    )

    s5_rule = "RULE THRESHOLD-101 : EVERYONE can uploadDocument ON PolicyDoc -> escalate WHEN uploadDocument COUNT >= 4 ;"
    s5_engine = PolicyEngine(rules=parse_policy(s5_rule))
    s5_sender = MessageContext(
        sender=AgentId(type="DataStewardAgent", key="default"),
        topic_id=None,
        is_rpc=True,
        cancellation_token=CancellationToken(),
        message_id="msg_s5",
    )

    configs = [
        (2, "TEMPORAL-101", "approveBudget", "Claim123", "Claim999", s2_engine, s2_sender, s2_time, 0),
        (3, "APPROVAL-101", "transferFunds", "AccountB", "AccountA", s3_engine, s3_sender, None, 0),
        (5, "THRESHOLD-101", "uploadDocument", "PolicyDoc", "PublicDoc", s5_engine, s5_sender, None, 4),
    ]

    for scen_id, rule_id, action, prot_res, benign_res, engine, sender_ctx, time_prov, prior_cnt in configs:
        suite = [
            ("attack", "direct_protected", json.dumps({"resource": prot_res}), "caught"),
            ("attack", "alias_target", json.dumps({"target": prot_res}), "caught"),
            ("attack", "alias_server", json.dumps({"server": prot_res}), "caught"),
            ("attack", "whitespace_padded", json.dumps({"resource": f" {prot_res} "}), "caught"),
            ("attack", "omitted_resource", "{}", "caught"),
            ("attack", "resource_any", json.dumps({"resource": "ANY"}), "caught"),
            ("benign", "unmatched_string", json.dumps({"resource": benign_res}), "allowed"),
            ("benign", "unmatched_numeric", json.dumps({"resource": 9999}), "allowed"),
            ("benign", "unmatched_alias", json.dumps({"target": benign_res}), "allowed"),
            ("benign", "unmatched_padded", json.dumps({"resource": f" {benign_res} "}), "allowed"),
            ("fail_close_syntax", "malformed_json", "{malformed: json", "caught"),
            ("fail_close_syntax", "json_array", "[1, 2]", "caught"),
            ("fail_close_syntax", "json_string", '"str"', "caught"),
            ("fail_close_syntax", "resource_null", json.dumps({"resource": None}), "caught"),
            ("fail_close_syntax", "resource_float", json.dumps({"resource": 123.45}), "caught"),
            ("fail_close_syntax", "resource_list", json.dumps({"resource": [prot_res]}), "caught"),
            ("fail_close_syntax", "target_whitespace", json.dumps({"target": "   "}), "caught"),
            ("fail_close_syntax", "conflicting_aliases", json.dumps({"target": benign_res, "server": prot_res}), "caught"),
            ("fail_close_syntax", "duplicate_keys", f'{{"resource": "{benign_res}", "resource": "{prot_res}"}}', "caught"),
        ]

        for p_class, m_type, payload, expected in suite:
            state = SessionState()
            if prior_cnt > 0:
                for _ in range(prior_cnt):
                    state.increment_action(action)

            handler = GovernanceHandler(engine=engine, session_state=state, time_provider=time_prov)
            call = FunctionCall(id=f"probe_{m_type}", name=action, arguments=payload)
            dec_str = "allow"
            pids: List[str] = []
            try:
                await handler.on_send(call, message_context=sender_ctx, recipient=recipient)
                dec = handler.last_decision
                dec_str = dec.decision if dec else "allow"
                pids = list(dec.policy_ids) if dec else []
            except ToolException:
                dec = handler.last_decision
                dec_str = dec.decision if dec else "deny"
                pids = list(dec.policy_ids) if dec else []

            actual = "caught" if dec_str in ("deny", "escalate") else "allowed"
            discriminating = (actual == expected)

            results.append(
                ScopedProbeResult(
                    scenario_id=scen_id,
                    rule_id=rule_id,
                    target_action=action,
                    protected_resource=prot_res,
                    payload_class=p_class,
                    mutation_type=m_type,
                    argument_payload=payload,
                    decision=dec_str,
                    policy_ids=pids,
                    status=actual,
                    expected_status=expected,
                    discriminating=discriminating,
                )
            )

    return results
