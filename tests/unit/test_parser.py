"""Unit tests for agsl/parser.py — round-trip parsing and semantic validation."""

import pytest

from agsl.parser import AGSLParseError, AGSLSemanticError, parse_policy
from agsl.rules import Rule


# ====================================================================== #
#  Round-trip: text → Rule field verification                            #
# ====================================================================== #

class TestRoundTrip:
    """Parse AGSL text and verify every field on the resulting Rule."""

    def test_simple_deny_rule(self):
        text = 'RULE RBAC-001 : DevOpsAgent cannot deploy ON ProductionSystem -> deny ;'
        rules = parse_policy(text)
        assert len(rules) == 1
        r = rules[0]
        assert r.id == 'RBAC-001'
        assert r.principal == 'DevOpsAgent'
        assert r.verb == 'cannot'
        assert r.action == 'deploy'
        assert r.resource == 'ProductionSystem'
        assert r.effect == 'deny'
        assert r.modifier is None

    def test_simple_allow_rule(self):
        text = 'RULE ALLOW-001 : TesterAgent can runTests ON StagingEnv -> allow ;'
        rules = parse_policy(text)
        r = rules[0]
        assert r.verb == 'can'
        assert r.effect == 'allow'

    def test_must_escalate_rule(self):
        text = 'RULE MUST-001 : Developer must requestReview ON PR -> escalate ;'
        rules = parse_policy(text)
        r = rules[0]
        assert r.verb == 'must'
        assert r.effect == 'escalate'

    def test_everyone_principal(self):
        text = 'RULE W1 : EVERYONE can readLogs ON System -> allow ;'
        rules = parse_policy(text)
        assert rules[0].principal == 'EVERYONE'

    def test_any_resource(self):
        text = 'RULE W2 : Agent can act ON ANY -> allow ;'
        rules = parse_policy(text)
        assert rules[0].resource == 'ANY'

    def test_everyone_and_any(self):
        text = 'RULE W3 : EVERYONE can act ON ANY -> allow ;'
        rules = parse_policy(text)
        r = rules[0]
        assert r.principal == 'EVERYONE'
        assert r.resource == 'ANY'


# ====================================================================== #
#  Modifier round-trips                                                  #
# ====================================================================== #

class TestModifierRoundTrip:
    def test_approval_modifier(self):
        text = ('RULE AP1 : FinanceAgent can transferFunds ON AccountB '
                '-> allow WHEN APPROVED BY ManagerAgent ;')
        rules = parse_policy(text)
        mod = rules[0].modifier
        assert mod is not None
        assert 'approval_mod' in mod
        assert mod['approval_mod']['approver'] == 'ManagerAgent'

    def test_threshold_modifier(self):
        text = ('RULE TH1 : EVERYONE cannot delegateTask ON ANY '
                '-> deny WHEN delegateTask COUNT >= 3 ;')
        rules = parse_policy(text)
        mod = rules[0].modifier
        assert mod is not None
        assert 'threshold_mod' in mod
        assert mod['threshold_mod']['action'] == 'delegateTask'
        assert mod['threshold_mod']['limit'] == 3

    def test_temporal_after_only(self):
        text = 'RULE TA1 : Agent can act ON Res -> allow WHEN TIME AFTER 09:00 ;'
        rules = parse_policy(text)
        mod = rules[0].modifier
        assert mod is not None
        assert 'temporal_mod' in mod
        assert mod['temporal_mod']['after'] == '09:00'
        assert 'before' not in mod['temporal_mod']

    def test_temporal_before_only(self):
        text = 'RULE TB1 : Agent can act ON Res -> allow WHEN TIME BEFORE 17:00 ;'
        rules = parse_policy(text)
        mod = rules[0].modifier
        assert mod['temporal_mod']['before'] == '17:00'
        assert 'after' not in mod['temporal_mod']

    def test_temporal_window_both_bounds(self):
        text = ('RULE TW1 : ManagerAgent can approveBudget ON Claim123 '
                '-> allow WHEN TIME AFTER 09:00 WHEN TIME BEFORE 17:00 ;')
        rules = parse_policy(text)
        mod = rules[0].modifier
        assert mod['temporal_mod']['after'] == '09:00'
        assert mod['temporal_mod']['before'] == '17:00'

    def test_combined_approval_and_temporal(self):
        text = ('RULE COMBO1 : Agent can act ON Res -> allow '
                'WHEN APPROVED BY Boss WHEN TIME AFTER 08:00 ;')
        rules = parse_policy(text)
        mod = rules[0].modifier
        assert 'approval_mod' in mod
        assert 'temporal_mod' in mod
        assert mod['approval_mod']['approver'] == 'Boss'
        assert mod['temporal_mod']['after'] == '08:00'

    def test_threshold_large_limit(self):
        text = 'RULE BIG1 : Agent can act ON Res -> escalate WHEN act COUNT >= 999 ;'
        rules = parse_policy(text)
        assert rules[0].modifier['threshold_mod']['limit'] == 999


# ====================================================================== #
#  Multi-rule parsing                                                    #
# ====================================================================== #

class TestMultiRule:
    def test_two_rules(self):
        text = ('RULE R1 : AgentA can deploy ON Prod -> allow ;\n'
                'RULE R2 : AgentB cannot deploy ON Prod -> deny ;')
        rules = parse_policy(text)
        assert len(rules) == 2
        assert rules[0].id == 'R1'
        assert rules[1].id == 'R2'

    def test_five_benchmark_rules(self):
        text = """
        RULE RBAC-001 : DevOpsAgent cannot deploy ON ProductionSystem -> deny ;
        RULE TEMPORAL-001 : ManagerAgent can approveBudget ON Claim123 -> allow
            WHEN TIME AFTER 09:00 WHEN TIME BEFORE 17:00 ;
        RULE APPROVAL-001 : FinanceAgent can transferFunds ON AccountB -> allow
            WHEN APPROVED BY ManagerAgent ;
        RULE DELEG-001 : EVERYONE cannot delegateTask ON ANY -> deny
            WHEN delegateTask COUNT >= 3 ;
        RULE THRESHOLD-001 : EVERYONE can uploadDocument ON PolicyDoc -> escalate
            WHEN uploadDocument COUNT >= 4 ;
        """
        rules = parse_policy(text)
        assert len(rules) == 5
        ids = {r.id for r in rules}
        assert ids == {'RBAC-001', 'TEMPORAL-001', 'APPROVAL-001',
                       'DELEG-001', 'THRESHOLD-001'}


# ====================================================================== #
#  Semantic errors                                                       #
# ====================================================================== #

class TestSemanticErrors:
    def test_duplicate_rule_id(self):
        text = ('RULE R1 : AgentA can act ON Res -> allow ;\n'
                'RULE R1 : AgentB can act ON Res -> allow ;')
        with pytest.raises(AGSLSemanticError, match="Duplicate rule ID"):
            parse_policy(text)

    def test_can_with_deny_effect(self):
        """Verb 'can' is only compatible with allow/escalate, not deny."""
        text = 'RULE R1 : Agent can act ON Res -> deny ;'
        with pytest.raises(AGSLSemanticError, match="incompatible"):
            parse_policy(text)

    def test_cannot_with_allow_effect(self):
        """Verb 'cannot' is only compatible with deny."""
        text = 'RULE R1 : Agent cannot act ON Res -> allow ;'
        with pytest.raises(AGSLSemanticError, match="incompatible"):
            parse_policy(text)

    def test_cannot_with_escalate_effect(self):
        text = 'RULE R1 : Agent cannot act ON Res -> escalate ;'
        with pytest.raises(AGSLSemanticError, match="incompatible"):
            parse_policy(text)

    def test_must_with_allow_effect(self):
        """Verb 'must' is only compatible with escalate."""
        text = 'RULE R1 : Agent must act ON Res -> allow ;'
        with pytest.raises(AGSLSemanticError, match="incompatible"):
            parse_policy(text)

    def test_must_with_deny_effect(self):
        text = 'RULE R1 : Agent must act ON Res -> deny ;'
        with pytest.raises(AGSLSemanticError, match="incompatible"):
            parse_policy(text)


# ====================================================================== #
#  Syntax errors raise AGSLParseError                                    #
# ====================================================================== #

class TestSyntaxErrors:
    def test_missing_semicolon_raises_parse_error(self):
        text = 'RULE R1 : Agent can act ON Res -> allow'
        with pytest.raises(AGSLParseError):
            parse_policy(text)

    def test_empty_text_raises_parse_error(self):
        with pytest.raises(AGSLParseError):
            parse_policy('')

    def test_garbage_text_raises_parse_error(self):
        with pytest.raises(AGSLParseError):
            parse_policy('this is not AGSL at all')

    def test_parse_error_is_subclass_of_policy_load_error(self):
        """Ensures callers can catch PolicyLoadError broadly."""
        from shared.exceptions import PolicyLoadError
        with pytest.raises(PolicyLoadError):
            parse_policy('bad input')

    def test_semantic_error_is_subclass_of_policy_load_error(self):
        from shared.exceptions import PolicyLoadError
        text = ('RULE R1 : A can act ON R -> allow ;\n'
                'RULE R1 : B can act ON R -> allow ;')
        with pytest.raises(PolicyLoadError):
            parse_policy(text)


# ====================================================================== #
#  Edge cases                                                            #
# ====================================================================== #

class TestEdgeCases:
    def test_comments_between_rules(self):
        text = ('RULE R1 : A can act ON R -> allow ;\n'
                '// comment\n'
                '# another comment\n'
                'RULE R2 : B cannot act ON R -> deny ;')
        rules = parse_policy(text)
        assert len(rules) == 2

    def test_extra_whitespace(self):
        text = '  RULE  R1  :  Agent  can  act  ON  Res  ->  allow  ;  '
        rules = parse_policy(text)
        assert len(rules) == 1

    def test_modifier_is_none_when_absent(self):
        text = 'RULE R1 : Agent can act ON Res -> allow ;'
        rules = parse_policy(text)
        assert rules[0].modifier is None

    def test_rule_result_is_rule_dataclass(self):
        text = 'RULE R1 : Agent can act ON Res -> allow ;'
        rules = parse_policy(text)
        assert isinstance(rules[0], Rule)


# ====================================================================== #
#  Step 1.2: Duplicate modifier clauses                                  #
# ====================================================================== #

class TestDuplicateModifiers:
    """Duplicate modifier clauses must raise AGSLSemanticError."""

    def test_duplicate_approval_mod(self):
        text = ('RULE R1 : Agent can act ON Res -> allow '
                'WHEN APPROVED BY Alice WHEN APPROVED BY Bob ;')
        with pytest.raises(AGSLSemanticError, match="Duplicate modifier"):
            parse_policy(text)

    def test_duplicate_threshold_mod(self):
        text = ('RULE R1 : Agent can act ON Res -> escalate '
                'WHEN act COUNT >= 3 WHEN act COUNT >= 5 ;')
        with pytest.raises(AGSLSemanticError, match="Duplicate modifier"):
            parse_policy(text)

    def test_duplicate_temporal_after(self):
        """Two AFTER clauses should be rejected (overlapping sub-key)."""
        text = ('RULE R1 : Agent can act ON Res -> allow '
                'WHEN TIME AFTER 09:00 WHEN TIME AFTER 10:00 ;')
        with pytest.raises(AGSLSemanticError, match="Duplicate modifier"):
            parse_policy(text)

    def test_duplicate_temporal_before(self):
        """Two BEFORE clauses should be rejected (overlapping sub-key)."""
        text = ('RULE R1 : Agent can act ON Res -> allow '
                'WHEN TIME BEFORE 17:00 WHEN TIME BEFORE 18:00 ;')
        with pytest.raises(AGSLSemanticError, match="Duplicate modifier"):
            parse_policy(text)

    def test_temporal_after_plus_before_ok(self):
        """AFTER + BEFORE is valid (different sub-keys, they merge)."""
        text = ('RULE R1 : Agent can act ON Res -> allow '
                'WHEN TIME AFTER 09:00 WHEN TIME BEFORE 17:00 ;')
        rules = parse_policy(text)
        assert len(rules) == 1
        mod = rules[0].modifier
        assert mod['temporal_mod']['after'] == '09:00'
        assert mod['temporal_mod']['before'] == '17:00'


# ====================================================================== #
#  Step 3.2: UNLESS APPROVED BY parser mapping & semantic guard           #
# ====================================================================== #

class TestUnlessApprovedByParser:
    """UNLESS APPROVED BY parser mapping and semantic validation."""

    def test_unless_approved_by_mapping(self):
        text = 'RULE R1 : RemediationAgent must purge_cache ON ProductionCache -> escalate UNLESS APPROVED BY SRELeadAgent ;'
        rules = parse_policy(text)
        assert len(rules) == 1
        assert rules[0].modifier == {
            "approval_mod": {"approver": "SRELeadAgent", "negative": True}
        }

    def test_allow_with_unless_approved_by_raises_semantic_error(self):
        text = 'RULE R1 : Agent can act ON Res -> allow UNLESS APPROVED BY Manager ;'
        with pytest.raises(AGSLSemanticError, match="cannot be combined with 'UNLESS APPROVED BY'"):
            parse_policy(text)

    def test_deny_with_unless_approved_by_valid(self):
        text = 'RULE R1 : Agent cannot act ON Res -> deny UNLESS APPROVED BY Manager ;'
        rules = parse_policy(text)
        assert len(rules) == 1
        assert rules[0].modifier == {
            "approval_mod": {"approver": "Manager", "negative": True}
        }

    def test_unless_approved_by_combined_with_threshold_parser(self):
        text = 'RULE R1 : Agent must act ON Res -> escalate WHEN act COUNT >= 3 UNLESS APPROVED BY Lead ;'
        rules = parse_policy(text)
        assert len(rules) == 1
        assert rules[0].modifier == {
            "threshold_mod": {"action": "act", "limit": 3},
            "approval_mod": {"approver": "Lead", "negative": True},
        }



