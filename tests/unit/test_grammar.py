"""Unit tests for agsl/grammar.lark — verifying grammar acceptance/rejection."""

import pytest

from agsl.parser import AGSLParseError, parse_policy


# ====================================================================== #
#  Valid inputs (grammar should accept)                                   #
# ====================================================================== #

class TestValidGrammar:
    """Verify that all valid AGSL constructs parse without error."""

    def test_simple_deny(self):
        text = 'RULE R1 : DevOpsAgent cannot deploy ON ProductionSystem -> deny ;'
        rules = parse_policy(text)
        assert len(rules) == 1

    def test_simple_allow(self):
        text = 'RULE R1 : TesterAgent can runTests ON StagingEnv -> allow ;'
        rules = parse_policy(text)
        assert len(rules) == 1

    def test_escalate_with_must(self):
        text = 'RULE R1 : Developer must requestReview ON PullRequest -> escalate ;'
        rules = parse_policy(text)
        assert len(rules) == 1

    def test_everyone_principal(self):
        text = 'RULE R1 : EVERYONE can readLogs ON SomeRes -> allow ;'
        rules = parse_policy(text)
        assert len(rules) == 1

    def test_any_resource(self):
        text = 'RULE R1 : EVERYONE can readLogs ON ANY -> allow ;'
        rules = parse_policy(text)
        assert len(rules) == 1

    def test_approval_modifier(self):
        text = 'RULE R1 : FinanceAgent can transferFunds ON AccountB -> allow WHEN APPROVED BY ManagerAgent ;'
        rules = parse_policy(text)
        assert len(rules) == 1

    def test_threshold_modifier(self):
        text = 'RULE R1 : EVERYONE cannot delegateTask ON ANY -> deny WHEN delegateTask COUNT >= 3 ;'
        rules = parse_policy(text)
        assert len(rules) == 1

    def test_temporal_after(self):
        text = 'RULE R1 : Agent can act ON Res -> allow WHEN TIME AFTER 09:00 ;'
        rules = parse_policy(text)
        assert len(rules) == 1

    def test_temporal_before(self):
        text = 'RULE R1 : Agent can act ON Res -> allow WHEN TIME BEFORE 17:00 ;'
        rules = parse_policy(text)
        assert len(rules) == 1

    def test_temporal_window(self):
        text = 'RULE R1 : Agent can act ON Res -> allow WHEN TIME AFTER 09:00 WHEN TIME BEFORE 17:00 ;'
        rules = parse_policy(text)
        assert len(rules) == 1

    def test_multiple_modifiers(self):
        text = ('RULE R1 : Agent can act ON Res -> allow '
                'WHEN APPROVED BY Boss WHEN TIME AFTER 09:00 ;')
        rules = parse_policy(text)
        assert len(rules) == 1

    def test_multiple_rules(self):
        text = ('RULE R1 : Agent can act ON Res -> allow ;\n'
                'RULE R2 : Other cannot act ON Res -> deny ;')
        rules = parse_policy(text)
        assert len(rules) == 2

    def test_rule_id_with_hyphens(self):
        text = 'RULE RBAC-001 : Agent can act ON Res -> allow ;'
        rules = parse_policy(text)
        assert rules[0].id == 'RBAC-001'

    def test_rule_id_with_underscores(self):
        text = 'RULE my_rule_1 : Agent can act ON Res -> allow ;'
        rules = parse_policy(text)
        assert rules[0].id == 'my_rule_1'

    def test_comments_are_ignored(self):
        text = ('// This is a comment\n'
                '# This is also a comment\n'
                'RULE R1 : Agent can act ON Res -> allow ;')
        rules = parse_policy(text)
        assert len(rules) == 1

    def test_multiline_rule(self):
        text = ('RULE R1 :\n'
                '    Agent can deploy\n'
                '    ON Prod\n'
                '    -> allow ;')
        rules = parse_policy(text)
        assert len(rules) == 1


# ====================================================================== #
#  Invalid inputs (grammar must reject)                                  #
# ====================================================================== #

class TestInvalidGrammar:
    """Verify that malformed AGSL raises AGSLParseError."""

    def test_missing_semicolon(self):
        text = 'RULE R1 : Agent can act ON Res -> allow'
        with pytest.raises(AGSLParseError):
            parse_policy(text)

    def test_missing_rule_keyword(self):
        text = 'R1 : Agent can act ON Res -> allow ;'
        with pytest.raises(AGSLParseError):
            parse_policy(text)

    def test_unknown_verb(self):
        text = 'RULE R1 : Agent shall act ON Res -> allow ;'
        with pytest.raises(AGSLParseError):
            parse_policy(text)

    def test_missing_effect(self):
        text = 'RULE R1 : Agent can act ON Res -> ;'
        with pytest.raises(AGSLParseError):
            parse_policy(text)

    def test_missing_on_keyword(self):
        text = 'RULE R1 : Agent can act Res -> allow ;'
        with pytest.raises(AGSLParseError):
            parse_policy(text)

    def test_missing_arrow(self):
        text = 'RULE R1 : Agent can act ON Res allow ;'
        with pytest.raises(AGSLParseError):
            parse_policy(text)

    def test_bad_effect_value(self):
        text = 'RULE R1 : Agent can act ON Res -> permit ;'
        with pytest.raises(AGSLParseError):
            parse_policy(text)

    def test_threshold_missing_count_keyword(self):
        text = 'RULE R1 : Agent can act ON Res -> allow WHEN act >= 5 ;'
        with pytest.raises(AGSLParseError):
            parse_policy(text)

    def test_temporal_missing_time_keyword(self):
        text = 'RULE R1 : Agent can act ON Res -> allow WHEN AFTER 09:00 ;'
        with pytest.raises(AGSLParseError):
            parse_policy(text)

    def test_empty_input(self):
        with pytest.raises(AGSLParseError):
            parse_policy('')

    def test_whitespace_only(self):
        with pytest.raises(AGSLParseError):
            parse_policy('   \n\n   ')

    def test_missing_principal(self):
        text = 'RULE R1 : can act ON Res -> allow ;'
        with pytest.raises(AGSLParseError):
            parse_policy(text)

    def test_missing_action(self):
        text = 'RULE R1 : Agent can ON Res -> allow ;'
        with pytest.raises(AGSLParseError):
            parse_policy(text)

    def test_missing_resource(self):
        text = 'RULE R1 : Agent can act ON -> allow ;'
        with pytest.raises(AGSLParseError):
            parse_policy(text)


# ====================================================================== #
#  Parse error includes line info                                        #
# ====================================================================== #

class TestErrorLineNumbers:
    def test_parse_error_has_line_attribute(self):
        text = 'RULE R1 : Agent can act ON Res -> allow'
        with pytest.raises(AGSLParseError) as exc_info:
            parse_policy(text)
        # The error should have a line attribute (int or None)
        assert hasattr(exc_info.value, 'line')


# ====================================================================== #
#  Step 1.3: Strict time literal validation                              #
# ====================================================================== #

class TestStrictTimeLiteral:
    """TIME_LITERAL regex must reject hours 24-29."""

    def test_valid_time_00_00(self):
        text = 'RULE R1 : Agent can act ON Res -> allow WHEN TIME AFTER 00:00 ;'
        rules = parse_policy(text)
        assert len(rules) == 1

    def test_valid_time_23_59(self):
        text = 'RULE R1 : Agent can act ON Res -> allow WHEN TIME BEFORE 23:59 ;'
        rules = parse_policy(text)
        assert len(rules) == 1

    def test_invalid_time_24_00(self):
        text = 'RULE R1 : Agent can act ON Res -> allow WHEN TIME AFTER 24:00 ;'
        with pytest.raises(AGSLParseError):
            parse_policy(text)

    def test_invalid_time_29_59(self):
        text = 'RULE R1 : Agent can act ON Res -> allow WHEN TIME AFTER 29:59 ;'
        with pytest.raises(AGSLParseError):
            parse_policy(text)

    def test_invalid_time_25_30(self):
        text = 'RULE R1 : Agent can act ON Res -> allow WHEN TIME BEFORE 25:30 ;'
        with pytest.raises(AGSLParseError):
            parse_policy(text)


# ====================================================================== #
#  Step 3.1: UNLESS APPROVED BY grammar acceptance                       #
# ====================================================================== #

class TestUnlessApprovedByGrammar:
    """UNLESS APPROVED BY clause grammar acceptance."""

    def test_unless_approved_by_escalate(self):
        text = 'RULE R1 : RemediationAgent must purge_cache ON ProductionCache -> escalate UNLESS APPROVED BY SRELeadAgent ;'
        rules = parse_policy(text)
        assert len(rules) == 1
        assert rules[0].id == 'R1'

    def test_unless_approved_by_deny(self):
        text = 'RULE R2 : DeployAgent cannot deploy ON Production -> deny UNLESS APPROVED BY ReleaseManager ;'
        rules = parse_policy(text)
        assert len(rules) == 1
        assert rules[0].id == 'R2'

    def test_unless_approved_by_combined_with_threshold(self):
        text = 'RULE R3 : Agent must act ON Res -> escalate WHEN act COUNT >= 2 UNLESS APPROVED BY Lead ;'
        rules = parse_policy(text)
        assert len(rules) == 1
        assert rules[0].id == 'R3'



