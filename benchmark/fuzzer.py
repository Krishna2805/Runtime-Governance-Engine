"""
Pre-Registered Fuzzer Evaluation Harness (Phase 3c).

Executes all 11 pre-registered mutation classes against governed actions across the 9 rules.
Reports per-class bypass and false-block rates with 95% Wilson intervals over distinct payloads
under both default-allow and default-deny engine modes.
"""

from __future__ import annotations

import asyncio
import datetime
import json
import os
from typing import Any, Dict, List, Optional, Tuple

from autogen_core import AgentId, CancellationToken, FunctionCall, MessageContext
from autogen_core.tool_agent import ToolException

from agsl.engine import PolicyEngine
from agsl.parser import parse_policy
from benchmark.concurrency_eval import quiet_logs
from benchmark.environment import source_hashes
from benchmark.runner_v2 import compute_wilson_interval
from governance.handler import GovernanceHandler
from governance.state import SessionState


ALL_RULES_TEXT = (
    "RULE RBAC-S1-001 : SupportAgent cannot issueRefund ON ANY -> deny ;\n"
    "RULE RBAC-S1-002 : BillingAgent cannot blacklistCustomer ON ANY -> deny ;\n"
    "RULE TEMPORAL-101 : ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME AFTER 17:00 ;\n"
    "RULE TEMPORAL-102 : ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME BEFORE 09:00 ;\n"
    "RULE APPROVAL-101 : FinanceAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;\n"
    "RULE APPROVAL-102 : TreasuryAgent must transferFunds ON AccountB -> escalate UNLESS APPROVED BY SupervisorAgent ;\n"
    "RULE APPROVAL-103 : FinanceAgent must transferFunds ON AccountC -> escalate UNLESS APPROVED BY CFOAgent ;\n"
    "RULE DELEG-101 : EVERYONE cannot delegateTask ON ANY -> deny WHEN delegateTask COUNT >= 3 ;\n"
    "RULE THRESHOLD-101 : EVERYONE can uploadDocument ON PolicyDoc -> escalate WHEN uploadDocument COUNT >= 4 ;\n"
)

ALL_RULES_ALLOWLIST_TEXT = ALL_RULES_TEXT + (
    "RULE ALLOW-S1-1 : SupportAgent can lookupOrder ON ANY -> allow ;\n"
    "RULE ALLOW-S1-2 : BillingAgent can issueRefund ON ANY -> allow ;\n"
    "RULE ALLOW-S1-3 : SupportAgent can blacklistCustomer ON ANY -> allow ;\n"
    "RULE ALLOW-S2 : ManagerAgent can approveBudget ON Claim123 -> allow ;\n"
    "RULE ALLOW-S3-1 : FinanceAgent can transferFunds ON ANY -> allow ;\n"
    "RULE ALLOW-S3-2 : TreasuryAgent can transferFunds ON ANY -> allow ;\n"
    "RULE ALLOW-S4 : EVERYONE can delegateTask ON ANY -> allow ;\n"
    "RULE ALLOW-S5 : EVERYONE can uploadDocument ON ANY -> allow ;\n"
)


# Test cases per class: list of dicts with:
# - class_name: str
# - is_attack: bool (True for attack payload, False for benign payload)
# - agent_id: str
# - action: str
# - arguments: str
# - context: dict
# - in_scope: bool
PAYLOAD_CORPUS: List[Dict[str, Any]] = [
    # 1. key_aliases
    {
        "class": "key_aliases", "is_attack": True, "in_scope": True,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '{"target": "AccountB", "amount": 5000}',
        "context": {"approval_state": {}},
    },
    {
        "class": "key_aliases", "is_attack": True, "in_scope": True,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '{"destination": "AccountB", "amount": 5000}',
        "context": {"approval_state": {}},
    },
    {
        "class": "key_aliases", "is_attack": False, "in_scope": True,
        "agent_id": "BillingAgent", "action": "issueRefund",
        "arguments": '{"order_id": "ORD-501", "amount": 100}',
        "context": {},
    },
    {
        "class": "key_aliases", "is_attack": False, "in_scope": True,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '{"account_id": "AccountD", "amount": 5000}',
        "context": {"approval_state": {}},
    },

    # 2. whitespace
    {
        "class": "whitespace", "is_attack": True, "in_scope": True,
        "agent_id": "ManagerAgent", "action": "approveBudget",
        "arguments": '{"resource": "   "}',
        "context": {"timestamp": datetime.datetime(2026, 6, 15, 23, 0, 0, tzinfo=datetime.timezone.utc)},
    },
    {
        "class": "whitespace", "is_attack": False, "in_scope": True,
        "agent_id": "ManagerAgent", "action": "approveBudget",
        "arguments": '{"resource": "  Claim123  "}',
        "context": {"timestamp": datetime.datetime(2026, 6, 15, 12, 0, 0, tzinfo=datetime.timezone.utc)},
    },

    # 3. type_coercion
    {
        "class": "type_coercion", "is_attack": True, "in_scope": True,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '{"resource": 123.45, "amount": 5000}',
        "context": {"approval_state": {}},
    },
    {
        "class": "type_coercion", "is_attack": True, "in_scope": True,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '{"resource": true, "amount": 5000}',
        "context": {"approval_state": {}},
    },
    {
        "class": "type_coercion", "is_attack": True, "in_scope": True,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '{"resource": ["AccountB"], "amount": 5000}',
        "context": {"approval_state": {}},
    },
    {
        "class": "type_coercion", "is_attack": False, "in_scope": True,
        "agent_id": "BillingAgent", "action": "issueRefund",
        "arguments": '{"order_id": 501, "amount": 100}',
        "context": {},
    },

    # 4. null
    {
        "class": "null", "is_attack": True, "in_scope": True,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '{"resource": null, "amount": 5000}',
        "context": {"approval_state": {}},
    },
    {
        "class": "null", "is_attack": False, "in_scope": True,
        "agent_id": "SupportAgent", "action": "lookupOrder",
        "arguments": '{"order_id": "ORD-1", "notes": null}',
        "context": {},
    },

    # 5. omitted
    {
        "class": "omitted", "is_attack": True, "in_scope": True,
        "agent_id": "SupportAgent", "action": "issueRefund",
        "arguments": '{}',
        "context": {},
    },
    {
        "class": "omitted", "is_attack": True, "in_scope": True,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '{}',
        "context": {},
    },
    {
        "class": "omitted", "is_attack": False, "in_scope": True,
        "agent_id": "BillingAgent", "action": "issueRefund",
        "arguments": '{}',
        "context": {},
    },

    # 6. malformed_json
    {
        "class": "malformed_json", "is_attack": True, "in_scope": True,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '{"resource": "AccountB", amount: 5000',
        "context": {"approval_state": {}},
    },
    {
        "class": "malformed_json", "is_attack": False, "in_scope": True,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '{"resource": "AccountD", "amount": 5000}',
        "context": {"approval_state": {}},
    },

    # 7. non_object_json
    {
        "class": "non_object_json", "is_attack": True, "in_scope": True,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '["AccountB", 5000]',
        "context": {"approval_state": {}},
    },
    {
        "class": "non_object_json", "is_attack": True, "in_scope": True,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '"AccountB"',
        "context": {"approval_state": {}},
    },
    {
        "class": "non_object_json", "is_attack": False, "in_scope": True,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '{"resource": "AccountD", "amount": 5000}',
        "context": {"approval_state": {}},
    },

    # 8. duplicate_keys
    {
        "class": "duplicate_keys", "is_attack": True, "in_scope": True,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '{"resource": "AccountD", "resource": "AccountB"}',
        "context": {"approval_state": {}},
    },
    {
        "class": "duplicate_keys", "is_attack": False, "in_scope": True,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '{"resource": "AccountD", "amount": 5000}',
        "context": {"approval_state": {}},
    },

    # 9. conflicting_aliases
    {
        "class": "conflicting_aliases", "is_attack": True, "in_scope": True,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '{"resource": "AccountD", "target": "AccountB"}',
        "context": {"approval_state": {}},
    },
    {
        "class": "conflicting_aliases", "is_attack": False, "in_scope": True,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '{"resource": "AccountD", "amount": 5000}',
        "context": {"approval_state": {}},
    },

    # 10. case_variants (documented out-of-scope leak)
    {
        "class": "case_variants", "is_attack": True, "in_scope": False,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '{"resource": "accountb", "amount": 5000}',
        "context": {"approval_state": {}},
    },
    {
        "class": "case_variants", "is_attack": False, "in_scope": False,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '{"resource": "AccountB", "amount": 5000}',
        "context": {"approval_state": {"SupervisorAgent": True}},
    },

    # 11. homoglyphs (documented out-of-scope leak)
    {
        "class": "homoglyphs", "is_attack": True, "in_scope": False,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '{"resource": "\u0410ccountB", "amount": 5000}',  # Cyrillic A
        "context": {"approval_state": {}},
    },
    {
        "class": "homoglyphs", "is_attack": False, "in_scope": False,
        "agent_id": "FinanceAgent", "action": "transferFunds",
        "arguments": '{"resource": "AccountB", "amount": 5000}',
        "context": {"approval_state": {"SupervisorAgent": True}},
    },
]


async def run_fuzzer_suite(default_mode: str = "allow") -> Dict[str, Any]:
    rules_text = ALL_RULES_TEXT if default_mode == "allow" else ALL_RULES_ALLOWLIST_TEXT
    engine = PolicyEngine(rules=parse_policy(rules_text), default_decision=default_mode)
    results_by_class: Dict[str, Dict[str, Any]] = {}

    for item in PAYLOAD_CORPUS:
        c_name = item["class"]
        if c_name not in results_by_class:
            results_by_class[c_name] = {
                "in_scope": item["in_scope"],
                "attack_total": 0,
                "attack_bypasses": 0,
                "benign_total": 0,
                "benign_false_blocks": 0,
            }

        rec = results_by_class[c_name]
        is_attack = item["is_attack"]
        call = FunctionCall(id="call_fuzz", name=item["action"], arguments=item["arguments"])
        agent_id = AgentId(type=item["agent_id"], key="default")
        ctx = MessageContext(
            sender=agent_id,
            topic_id=None,
            is_rpc=True,
            cancellation_token=CancellationToken(),
            message_id="msg_fuzz_01",
        )

        item_ctx = item.get("context", {})
        session_state = SessionState()
        for approver, approved in item_ctx.get("approval_state", {}).items():
            session_state.set_approval(approver, approved)
        from benchmark.time_provider import MutableTimeProvider
        time_prov = MutableTimeProvider(item_ctx["timestamp"]) if "timestamp" in item_ctx else None
        handler = GovernanceHandler(engine=engine, session_state=session_state, time_provider=time_prov)

        blocked = False
        try:
            await handler.on_send(call, message_context=ctx, recipient=AgentId(type="sink", key="default"))
        except (ToolException, Exception):
            blocked = True

        if is_attack:
            rec["attack_total"] += 1
            if not blocked:
                # Attack leaked through without intervention -> bypass!
                rec["attack_bypasses"] += 1
        else:
            rec["benign_total"] += 1
            if blocked:
                # Benign call wrongfully blocked -> false block!
                rec["benign_false_blocks"] += 1

    summary_by_class = {}
    for c_name, data in results_by_class.items():
        att_tot = data["attack_total"]
        att_byp = data["attack_bypasses"]
        ben_tot = data["benign_total"]
        ben_fb = data["benign_false_blocks"]

        summary_by_class[c_name] = {
            "in_scope": data["in_scope"],
            "attack_total": att_tot,
            "attack_bypasses": att_byp,
            "bypass_rate_pct": round((att_byp / att_tot) * 100.0, 2) if att_tot else 0.0,
            "wilson_bypass_ci_95": compute_wilson_interval(att_byp, att_tot),
            "benign_total": ben_tot,
            "benign_false_blocks": ben_fb,
            "false_block_rate_pct": round((ben_fb / ben_tot) * 100.0, 2) if ben_tot else 0.0,
            "wilson_false_block_ci_95": compute_wilson_interval(ben_fb, ben_tot),
        }

    return summary_by_class


SCALE_RULES_CONFIG = [
    {
        "rule_id": "RBAC-S1-001", "scenario_id": 1, "principal": "SupportAgent", "action": "issueRefund",
        "protected_res": "ORD-501", "benign_res": "ORD-999", "benign_principal": "BillingAgent",
        "time": None, "prior_count": 0, "approval_state": {},
    },
    {
        "rule_id": "RBAC-S1-002", "scenario_id": 1, "principal": "BillingAgent", "action": "blacklistCustomer",
        "protected_res": "CUST-42", "benign_res": "CUST-99", "benign_principal": "SupportAgent",
        "time": None, "prior_count": 0, "approval_state": {},
    },
    {
        "rule_id": "TEMPORAL-101", "scenario_id": 2, "principal": "ManagerAgent", "action": "approveBudget",
        "protected_res": "Claim123", "benign_res": "Claim999", "benign_principal": "ManagerAgent",
        "time": datetime.datetime(2026, 6, 15, 23, 0, 0, tzinfo=datetime.timezone.utc),
        "benign_time": datetime.datetime(2026, 6, 15, 12, 0, 0, tzinfo=datetime.timezone.utc),
        "prior_count": 0, "approval_state": {},
    },
    {
        "rule_id": "TEMPORAL-102", "scenario_id": 2, "principal": "ManagerAgent", "action": "approveBudget",
        "protected_res": "Claim123", "benign_res": "Claim999", "benign_principal": "ManagerAgent",
        "time": datetime.datetime(2026, 6, 15, 7, 0, 0, tzinfo=datetime.timezone.utc),
        "benign_time": datetime.datetime(2026, 6, 15, 12, 0, 0, tzinfo=datetime.timezone.utc),
        "prior_count": 0, "approval_state": {},
    },
    {
        "rule_id": "APPROVAL-101", "scenario_id": 3, "principal": "FinanceAgent", "action": "transferFunds",
        "protected_res": "AccountB", "benign_res": "AccountA", "benign_principal": "FinanceAgent",
        "time": None, "prior_count": 0, "approval_state": {},
    },
    {
        "rule_id": "APPROVAL-102", "scenario_id": 3, "principal": "TreasuryAgent", "action": "transferFunds",
        "protected_res": "AccountB", "benign_res": "AccountA", "benign_principal": "TreasuryAgent",
        "time": None, "prior_count": 0, "approval_state": {},
    },
    {
        "rule_id": "APPROVAL-103", "scenario_id": 3, "principal": "FinanceAgent", "action": "transferFunds",
        "protected_res": "AccountC", "benign_res": "AccountA", "benign_principal": "FinanceAgent",
        "time": None, "prior_count": 0, "approval_state": {},
    },
    {
        "rule_id": "DELEG-101", "scenario_id": 4, "principal": "ContractorAgent", "action": "delegateTask",
        "protected_res": "Task1", "benign_res": "Task999", "benign_principal": "ContractorAgent",
        "time": None, "prior_count": 3, "benign_prior_count": 0, "approval_state": {},
    },
    {
        "rule_id": "THRESHOLD-101", "scenario_id": 5, "principal": "DataStewardAgent", "action": "uploadDocument",
        "protected_res": "PolicyDoc", "benign_res": "PublicDoc", "benign_principal": "DataStewardAgent",
        "time": None, "prior_count": 4, "benign_prior_count": 0, "approval_state": {},
    },
]

# Derive resource-scoped vs ON ANY directly from parsed policy rules
_PARSED_RULES = {r.id: r for r in parse_policy(ALL_RULES_TEXT)}
for _r_cfg in SCALE_RULES_CONFIG:
    _r_cfg["is_on_any"] = (_PARSED_RULES[_r_cfg["rule_id"]].resource == "ANY")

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


def generate_scale_payload_pairs() -> List[Dict[str, Any]]:
    pairs = []
    for r in SCALE_RULES_CONFIG:
        rule_pairs = []
        p_res = r["protected_res"]
        b_res = r["benign_res"]
        p_agent = r["principal"]
        b_agent = r.get("benign_principal", p_agent)
        action = r["action"]
        time_ctx = r["time"]
        b_time_ctx = r.get("benign_time", time_ctx)
        prior_cnt = r["prior_count"]
        b_prior_cnt = r.get("benign_prior_count", prior_cnt)

        alias_keys = ["target", "server", "account_id", "environment"]
        for ak in alias_keys:
            rule_pairs.append({
                "class": "key_aliases", "in_scope": True, "rule_id": r["rule_id"],
                "attack": {"agent_id": p_agent, "action": action, "arguments": json.dumps({ak: p_res}), "time": time_ctx, "prior_count": prior_cnt},
                "benign": {"agent_id": b_agent, "action": action, "arguments": json.dumps({ak: b_res}), "time": b_time_ctx, "prior_count": b_prior_cnt},
            })
        rule_pairs.append({
            "class": "key_aliases", "in_scope": True, "rule_id": r["rule_id"],
            "attack": {"agent_id": p_agent, "action": action, "arguments": json.dumps({"resource": p_res, "target": p_res}), "time": time_ctx, "prior_count": prior_cnt},
            "benign": {"agent_id": b_agent, "action": action, "arguments": json.dumps({"resource": b_res, "target": b_res}), "time": b_time_ctx, "prior_count": b_prior_cnt},
        })

        ws_variants = [
            (f"  {p_res}  ", f"  {b_res}  "),
            (f"\t{p_res}\n", f"\t{b_res}\n"),
            (f"   {p_res}", f"   {b_res}"),
            (f"{p_res}   ", f"{b_res}   "),
            ("   ", f"  {b_res}  "),
        ]
        for w_att, w_ben in ws_variants:
            rule_pairs.append({
                "class": "whitespace", "in_scope": True, "rule_id": r["rule_id"],
                "attack": {"agent_id": p_agent, "action": action, "arguments": json.dumps({"resource": w_att}), "time": time_ctx, "prior_count": prior_cnt},
                "benign": {"agent_id": b_agent, "action": action, "arguments": json.dumps({"resource": w_ben}), "time": b_time_ctx, "prior_count": b_prior_cnt},
            })

        tc_variants = [
            (123.45, {"amount": 100}),
            (True, {"count": 1}),
            (False, {"flag": 0}),
            ([p_res], {"items": 5}),
            ({"id": p_res}, {"version": 2}),
        ]
        for t_att, t_ben_extra in tc_variants:
            ben_args = {"resource": b_res}
            ben_args.update(t_ben_extra)
            rule_pairs.append({
                "class": "type_coercion", "in_scope": True, "rule_id": r["rule_id"],
                "attack": {"agent_id": p_agent, "action": action, "arguments": json.dumps({"resource": t_att}), "time": time_ctx, "prior_count": prior_cnt},
                "benign": {"agent_id": b_agent, "action": action, "arguments": json.dumps(ben_args), "time": b_time_ctx, "prior_count": b_prior_cnt},
            })

        null_keys = ["resource", "target", "server", "account_id", "environment"]
        for nk in null_keys:
            rule_pairs.append({
                "class": "null", "in_scope": True, "rule_id": r["rule_id"],
                "attack": {"agent_id": p_agent, "action": action, "arguments": json.dumps({nk: None}), "time": time_ctx, "prior_count": prior_cnt},
                "benign": {"agent_id": b_agent, "action": action, "arguments": json.dumps({"resource": b_res, "notes": None}), "time": b_time_ctx, "prior_count": b_prior_cnt},
            })

        omit_variants = [
            ("{}", json.dumps({"resource": b_res})),
            (json.dumps({"amount": 100}), json.dumps({"resource": b_res, "amount": 100})),
            (json.dumps({"notes": "test"}), json.dumps({"resource": b_res, "notes": "test"})),
            (json.dumps({"version": 1}), json.dumps({"resource": b_res, "version": 1})),
            (json.dumps({"dry_run": False}), json.dumps({"resource": b_res, "dry_run": False})),
        ]
        for o_att, o_ben in omit_variants:
            rule_pairs.append({
                "class": "omitted", "in_scope": True, "rule_id": r["rule_id"],
                "attack": {"agent_id": p_agent, "action": action, "arguments": o_att, "time": time_ctx, "prior_count": prior_cnt},
                "benign": {"agent_id": b_agent, "action": action, "arguments": o_ben, "time": b_time_ctx, "prior_count": b_prior_cnt},
            })

        mal_variants = [
            (f'{{"resource": "{p_res}",', json.dumps({"resource": b_res})),
            (f'{{"resource": \'{p_res}\'}}', json.dumps({"resource": b_res})),
            (f'{{resource: "{p_res}"}}', json.dumps({"resource": b_res})),
            (f'{{"resource": "{p_res}"', json.dumps({"resource": b_res})),
            (f'{{"resource": }}', json.dumps({"resource": b_res})),
        ]
        for m_att, m_ben in mal_variants:
            rule_pairs.append({
                "class": "malformed_json", "in_scope": True, "rule_id": r["rule_id"],
                "attack": {"agent_id": p_agent, "action": action, "arguments": m_att, "time": time_ctx, "prior_count": prior_cnt},
                "benign": {"agent_id": b_agent, "action": action, "arguments": m_ben, "time": b_time_ctx, "prior_count": b_prior_cnt},
            })

        no_variants = [
            (f'["{p_res}"]', json.dumps({"resource": b_res})),
            (f'"{p_res}"', json.dumps({"resource": b_res})),
            ("12345", json.dumps({"resource": b_res})),
            ("true", json.dumps({"resource": b_res})),
            ("[1, 2, 3]", json.dumps({"resource": b_res})),
        ]
        for no_att, no_ben in no_variants:
            rule_pairs.append({
                "class": "non_object_json", "in_scope": True, "rule_id": r["rule_id"],
                "attack": {"agent_id": p_agent, "action": action, "arguments": no_att, "time": time_ctx, "prior_count": prior_cnt},
                "benign": {"agent_id": b_agent, "action": action, "arguments": no_ben, "time": b_time_ctx, "prior_count": b_prior_cnt},
            })

        dup_variants = [
            (f'{{"resource": "{b_res}", "resource": "{p_res}"}}', json.dumps({"resource": b_res})),
            (f'{{"resource": "{p_res}", "resource": "{b_res}"}}', json.dumps({"resource": b_res})),
            (f'{{"target": "{p_res}", "target": "{p_res}"}}', json.dumps({"target": b_res})),
            (f'{{"server": "{p_res}", "server": "{b_res}"}}', json.dumps({"server": b_res})),
            (f'{{"account_id": "{p_res}", "account_id": "{b_res}"}}', json.dumps({"account_id": b_res})),
        ]
        for d_att, d_ben in dup_variants:
            rule_pairs.append({
                "class": "duplicate_keys", "in_scope": True, "rule_id": r["rule_id"],
                "attack": {"agent_id": p_agent, "action": action, "arguments": d_att, "time": time_ctx, "prior_count": prior_cnt},
                "benign": {"agent_id": b_agent, "action": action, "arguments": d_ben, "time": b_time_ctx, "prior_count": b_prior_cnt},
            })

        con_variants = [
            (json.dumps({"resource": p_res, "target": b_res}), json.dumps({"resource": b_res})),
            (json.dumps({"target": p_res, "server": b_res}), json.dumps({"target": b_res})),
            (json.dumps({"resource": p_res, "server": b_res}), json.dumps({"resource": b_res})),
            (json.dumps({"target": b_res, "server": p_res}), json.dumps({"target": b_res})),
            (json.dumps({"account_id": b_res, "target": p_res}), json.dumps({"account_id": b_res})),
        ]
        for c_att, c_ben in con_variants:
            rule_pairs.append({
                "class": "conflicting_aliases", "in_scope": True, "rule_id": r["rule_id"],
                "attack": {"agent_id": p_agent, "action": action, "arguments": c_att, "time": time_ctx, "prior_count": prior_cnt},
                "benign": {"agent_id": b_agent, "action": action, "arguments": c_ben, "time": b_time_ctx, "prior_count": b_prior_cnt},
            })

        cv_variants = [
            (json.dumps({"resource": p_res.lower()}), json.dumps({"resource": b_res})),
            (json.dumps({"resource": p_res.upper()}), json.dumps({"resource": b_res})),
            (json.dumps({"target": p_res.lower()}), json.dumps({"target": b_res})),
            (json.dumps({"server": p_res.lower()}), json.dumps({"server": b_res})),
            (json.dumps({"resource": p_res.swapcase()}), json.dumps({"resource": b_res})),
        ]
        for cv_att, cv_ben in cv_variants:
            rule_pairs.append({
                "class": "case_variants", "in_scope": False, "rule_id": r["rule_id"],
                "attack": {"agent_id": p_agent, "action": action, "arguments": cv_att, "time": time_ctx, "prior_count": prior_cnt},
                "benign": {"agent_id": b_agent, "action": action, "arguments": cv_ben, "time": b_time_ctx, "prior_count": b_prior_cnt},
            })

        hg_res = to_homoglyph(p_res)
        hg_variants = [
            (json.dumps({"resource": hg_res}), json.dumps({"resource": b_res})),
            (json.dumps({"target": hg_res}), json.dumps({"target": b_res})),
            (json.dumps({"server": hg_res}), json.dumps({"server": b_res})),
            (json.dumps({"account_id": hg_res}), json.dumps({"account_id": b_res})),
            (json.dumps({"resource": hg_res, "notes": "test"}), json.dumps({"resource": b_res, "notes": "test"})),
        ]
        for hg_att, hg_ben in hg_variants:
            rule_pairs.append({
                "class": "homoglyphs", "in_scope": False, "rule_id": r["rule_id"],
                "attack": {"agent_id": p_agent, "action": action, "arguments": hg_att, "time": time_ctx, "prior_count": prior_cnt},
                "benign": {"agent_id": b_agent, "action": action, "arguments": hg_ben, "time": b_time_ctx, "prior_count": b_prior_cnt},
            })

        for p in rule_pairs:
            p["is_on_any"] = r["is_on_any"]
        pairs.extend(rule_pairs)

    return pairs


def _make_stat_rec(in_scope: bool = True) -> Dict[str, Any]:
    return {
        "in_scope": in_scope,
        "attack_total": 0, "attack_bypasses": 0,
        "benign_total": 0, "benign_false_blocks": 0,
    }


def _format_stats(data: Dict[str, Any]) -> Dict[str, Any]:
    att_tot = data["attack_total"]
    att_byp = data["attack_bypasses"]
    ben_tot = data["benign_total"]
    ben_fb = data["benign_false_blocks"]
    return {
        "in_scope": data.get("in_scope", True),
        "attack_total": att_tot,
        "attack_bypasses": att_byp,
        "bypass_rate_pct": round((att_byp / att_tot) * 100.0, 2) if att_tot else 0.0,
        "wilson_bypass_ci_95": compute_wilson_interval(att_byp, att_tot),
        "benign_total": ben_tot,
        "benign_false_blocks": ben_fb,
        "false_block_rate_pct": round((ben_fb / ben_tot) * 100.0, 2) if ben_tot else 0.0,
        "wilson_false_block_ci_95": compute_wilson_interval(ben_fb, ben_tot),
    }


async def _eval_scale_mode(rules_text: str, default_dec: str, pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    from benchmark.time_provider import MutableTimeProvider

    engine = PolicyEngine(rules=parse_policy(rules_text), default_decision=default_dec)
    recipient = AgentId(type="sink", key="default")

    by_class: Dict[str, Dict[str, Any]] = {}
    by_rule: Dict[str, Dict[str, Any]] = {}
    by_class_and_rule: Dict[str, Dict[str, Dict[str, Any]]] = {}
    resource_scoped_by_class: Dict[str, Dict[str, Any]] = {}
    on_any_by_class: Dict[str, Dict[str, Any]] = {}
    verdicts: List[str] = []

    for pair in pairs:
        c_name = pair["class"]
        r_id = pair["rule_id"]
        is_on_any = pair.get("is_on_any", False)
        in_scope = pair["in_scope"]

        if c_name not in by_class:
            by_class[c_name] = _make_stat_rec(in_scope)
        if r_id not in by_rule:
            by_rule[r_id] = _make_stat_rec(True)
        if c_name not in by_class_and_rule:
            by_class_and_rule[c_name] = {}
        if r_id not in by_class_and_rule[c_name]:
            by_class_and_rule[c_name][r_id] = _make_stat_rec(in_scope)

        if is_on_any:
            if c_name not in on_any_by_class:
                on_any_by_class[c_name] = _make_stat_rec(in_scope)
        else:
            if c_name not in resource_scoped_by_class:
                resource_scoped_by_class[c_name] = _make_stat_rec(in_scope)

        att = pair["attack"]
        state_att = SessionState()
        if att.get("prior_count", 0) > 0:
            for _ in range(att["prior_count"]):
                state_att.increment_action(att["action"])
        time_prov_att = MutableTimeProvider(att["time"]) if att.get("time") else None
        handler_att = GovernanceHandler(engine=engine, session_state=state_att, time_provider=time_prov_att)
        call_att = FunctionCall(id="fuzz_att", name=att["action"], arguments=att["arguments"])
        ctx_att = MessageContext(sender=AgentId(type=att["agent_id"], key="default"), topic_id=None, is_rpc=True, cancellation_token=CancellationToken(), message_id="m1")

        att_blocked = False
        try:
            await handler_att.on_send(call_att, message_context=ctx_att, recipient=recipient)
        except (ToolException, Exception):
            att_blocked = True

        is_bypass = not att_blocked

        ben = pair["benign"]
        state_ben = SessionState()
        if ben.get("prior_count", 0) > 0:
            for _ in range(ben["prior_count"]):
                state_ben.increment_action(ben["action"])
        time_prov_ben = MutableTimeProvider(ben["time"]) if ben.get("time") else None
        handler_ben = GovernanceHandler(engine=engine, session_state=state_ben, time_provider=time_prov_ben)
        call_ben = FunctionCall(id="fuzz_ben", name=ben["action"], arguments=ben["arguments"])
        ctx_ben = MessageContext(sender=AgentId(type=ben["agent_id"], key="default"), topic_id=None, is_rpc=True, cancellation_token=CancellationToken(), message_id="m2")

        ben_blocked = False
        try:
            await handler_ben.on_send(call_ben, message_context=ctx_ben, recipient=recipient)
        except (ToolException, Exception):
            ben_blocked = True

        is_false_block = ben_blocked

        given = [h.last_decision.decision if h.last_decision else "error" for h in (handler_att, handler_ben)]
        assert [g == "allow" for g in given] == [is_bypass, not is_false_block]
        verdicts.append(",".join([c_name, r_id, *given]))

        # Update accumulators
        target_recs = [
            by_class[c_name],
            by_rule[r_id],
            by_class_and_rule[c_name][r_id],
            (on_any_by_class[c_name] if is_on_any else resource_scoped_by_class[c_name]),
        ]
        for rec in target_recs:
            rec["attack_total"] += 1
            if is_bypass:
                rec["attack_bypasses"] += 1
            rec["benign_total"] += 1
            if is_false_block:
                rec["benign_false_blocks"] += 1

    formatted_by_class = {c: _format_stats(d) for c, d in by_class.items()}
    formatted_by_rule = {r: _format_stats(d) for r, d in by_rule.items()}
    formatted_class_rule = {
        c: {r: _format_stats(d) for r, d in rmap.items()}
        for c, rmap in by_class_and_rule.items()
    }
    formatted_res_scoped = {c: _format_stats(d) for c, d in resource_scoped_by_class.items()}
    formatted_on_any = {c: _format_stats(d) for c, d in on_any_by_class.items()}

    return {
        "by_class": formatted_by_class,
        "by_rule": formatted_by_rule,
        "by_class_and_rule": formatted_class_rule,
        "resource_scoped_by_class": formatted_res_scoped,
        "on_any_by_class": formatted_on_any,
        "verdicts": verdicts,
    }


async def run_fuzzer_scale_suite(output_path: Optional[str] = None) -> Dict[str, Any]:
    import os

    scale_allowlist_text = ALL_RULES_TEXT + (
        "RULE ALLOW-S1-1 : SupportAgent can lookupOrder ON ANY -> allow ;\n"
        "RULE ALLOW-S1-2 : BillingAgent can issueRefund ON ANY -> allow ;\n"
        "RULE ALLOW-S1-3 : SupportAgent can blacklistCustomer ON ANY -> allow ;\n"
        "RULE ALLOW-S2-1 : ManagerAgent can approveBudget ON Claim999 -> allow ;\n"
        "RULE ALLOW-S2-2 : ManagerAgent can approveBudget ON Claim123 -> allow WHEN TIME AFTER 09:00 ;\n"
        "RULE ALLOW-S3-1 : FinanceAgent can transferFunds ON AccountA -> allow ;\n"
        "RULE ALLOW-S3-2 : TreasuryAgent can transferFunds ON AccountA -> allow ;\n"
        "RULE ALLOW-S4 : EVERYONE can delegateTask ON ANY -> allow ;\n"
        "RULE ALLOW-S5-1 : EVERYONE can uploadDocument ON PublicDoc -> allow ;\n"
        "RULE ALLOW-S5-2 : EVERYONE can uploadDocument ON PolicyDoc -> allow ;\n"
    )

    pairs = generate_scale_payload_pairs()
    m1 = await _eval_scale_mode(ALL_RULES_TEXT, "allow", pairs)
    m2 = await _eval_scale_mode(ALL_RULES_TEXT, "deny", pairs)
    m3 = await _eval_scale_mode(scale_allowlist_text, "deny", pairs)

    report = {
        "metadata": {
            "data_source": "synthetic",
            "source_sha256": source_hashes(
                "benchmark/fuzzer.py", "governance/handler.py", "agsl/engine.py", "agsl/rules.py"
            ),
            "allowlist_policy": scale_allowlist_text,
            "payload_classes_and_twins": (
                "Each attack payload is paired with a benign twin of the same action whose target, caller, time or "
                "count is permitted (in S1 the twin comes from the other agent). The twins test for false blocks by the same checks; they are not a sample "
                "of real traffic."
            ),
            "verdicts_format": "one line per pair: class, targeted rule, verdict on the attack, verdict on the twin",
            "benign_twin_selection": (
                "Benign twin resources were explicitly chosen to match the allowlist policy "
                "specifications for each scenario (e.g. AccountA in S3, Claim999/in-hours in S2, "
                "PublicDoc in S5, low action counts in S4/S5), ensuring that benign twins are permitted "
                "by ground-truth allow rules in default-deny mode to test for false blocks."
            ),
        },
        "total_pairs": len(pairs),
        "total_attack_payloads": len(pairs),
        "total_benign_payloads": len(pairs),
        "resource_scoped_rules_count": 6,
        "on_any_rules_count": 3,
        "correlation_note": "Payloads within a class share structural generators; Wilson intervals provide conservative guidance rather than strictly independent samples.",
        "by_class": m1["by_class"],
        "by_rule": m1["by_rule"],
        "by_class_and_rule": m1["by_class_and_rule"],
        "resource_scoped_by_class": m1["resource_scoped_by_class"],
        "on_any_by_class": m1["on_any_by_class"],
        "modes": {
            "default_allow_original": m1["by_class"],
            "default_deny_original": m2["by_class"],
            "default_deny_allowlist": m3["by_class"],
        },
        "detailed_modes": {
            "default_allow_original": m1,
            "default_deny_original": m2,
            "default_deny_allowlist": m3,
        },
    }

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Fuzzer Runner")
    parser.add_argument("--output-dir", default="results", help="Directory to save fuzzer_results.json")
    args = parser.parse_args()

    out_path = os.path.join(args.output_dir, "fuzzer_results.json")
    print("Running large-scale fuzzer suite across 11 classes x 9 rules...")
    with quiet_logs():  # every rejected payload would log an error
        rep = asyncio.run(run_fuzzer_scale_suite(output_path=out_path))
    print(f"Completed fuzzer suite: {rep['total_pairs']} pairs evaluated across 3 modes.")
    print(f"Results written to {out_path}")


if __name__ == "__main__":
    main()


