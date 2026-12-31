"""Unit tests for Phase 7.1: RESOURCE_ID grammar extension.

Verifies that the new RESOURCE_ID terminal correctly handles:
- Dotted filenames (auth_engine.py)
- Dotfiles (.env)
- Hyphenated identifiers (payment-gateway-01)
- Unix paths (/var/log/syslog)
- Existing plain identifiers (backward compatibility)

Also validates the Scenario D demo policy file parses successfully.
"""


from agsl.parser import parse_policy
from agsl.rules import Rule


# ====================================================================== #
#  RESOURCE_ID — Extended resource name parsing                           #
# ====================================================================== #

class TestResourceIDTerminal:
    """Verify RESOURCE_ID accepts dots, hyphens, slashes in resource names."""

    def test_dotted_filename(self):
        """Resource names with dots (e.g., Python filenames)."""
        text = 'RULE TEST-1 : Agent cannot write_file ON auth_engine.py -> deny ;'
        rules = parse_policy(text)
        assert len(rules) == 1
        assert rules[0].resource == 'auth_engine.py'

    def test_dotfile(self):
        """Resource names starting with a dot (e.g., .env, .gitignore)."""
        text = 'RULE TEST-2 : Agent cannot read_file ON .env -> deny ;'
        rules = parse_policy(text)
        assert len(rules) == 1
        assert rules[0].resource == '.env'

    def test_hyphenated_name(self):
        """Resource names with hyphens (e.g., Kubernetes pod names)."""
        text = 'RULE TEST-3 : Agent cannot restart_pod ON payment-gateway-01 -> deny ;'
        rules = parse_policy(text)
        assert len(rules) == 1
        assert rules[0].resource == 'payment-gateway-01'

    def test_unix_path(self):
        """Resource names with forward slashes (Unix paths)."""
        text = 'RULE TEST-4 : Agent can read ON /var/log/syslog -> allow ;'
        rules = parse_policy(text)
        assert len(rules) == 1
        assert rules[0].resource == '/var/log/syslog'

    def test_plain_identifier_still_works(self):
        """Existing plain identifiers remain valid (backward compatibility)."""
        text = 'RULE TEST-5 : Agent can deploy ON ProductionSystem -> allow ;'
        rules = parse_policy(text)
        assert len(rules) == 1
        assert rules[0].resource == 'ProductionSystem'

    def test_any_wildcard_still_works(self):
        """ANY wildcard is unaffected by RESOURCE_ID addition."""
        text = 'RULE TEST-6 : Agent cannot act ON ANY -> deny ;'
        rules = parse_policy(text)
        assert len(rules) == 1
        assert rules[0].resource == 'ANY'

    def test_tilde_in_resource(self):
        """Resource names with tildes (e.g., home directory paths)."""
        text = 'RULE TEST-7 : Agent can read ON ~/config.yaml -> allow ;'
        rules = parse_policy(text)
        assert len(rules) == 1
        assert rules[0].resource == '~/config.yaml'

    def test_nested_path(self):
        """Deeply nested file paths as resources."""
        text = 'RULE TEST-8 : Agent cannot write ON src/core/auth.py -> deny ;'
        rules = parse_policy(text)
        assert len(rules) == 1
        assert rules[0].resource == 'src/core/auth.py'

    def test_resource_with_modifier(self):
        """RESOURCE_ID works correctly alongside modifiers."""
        text = ('RULE TEST-9 : RemediationAgent can purge_cache ON ProductionCache '
                '-> allow WHEN APPROVED BY SRELeadAgent ;')
        rules = parse_policy(text)
        assert len(rules) == 1
        assert rules[0].resource == 'ProductionCache'
        assert rules[0].modifier is not None
        assert rules[0].modifier['approval_mod']['approver'] == 'SRELeadAgent'

    def test_hyphenated_resource_with_threshold(self):
        """Hyphenated resources work with threshold modifiers."""
        text = ('RULE TEST-10 : EVERYONE can restart_pod ON payment-gateway-01 '
                '-> escalate WHEN restart_pod COUNT >= 3 ;')
        rules = parse_policy(text)
        assert len(rules) == 1
        assert rules[0].resource == 'payment-gateway-01'
        assert rules[0].modifier['threshold_mod']['limit'] == 3


# ====================================================================== #
#  ADR grammar test — parse exactly 5 rules from varied resource names    #
# ====================================================================== #

class TestADRGrammarValidation:
    """The 5-rule parse test specified in the implementation plan ADR."""

    _ADR_POLICY = """
    RULE TEST-1 : Agent cannot write_file ON auth_engine.py -> deny ;
    RULE TEST-2 : Agent cannot write_file ON .env -> deny ;
    RULE TEST-3 : Agent cannot restart_pod ON payment-gateway-01 -> deny ;
    RULE TEST-4 : Agent can read ON /var/log/syslog -> allow ;
    RULE TEST-5 : Agent can deploy ON ProductionSystem -> allow ;
    """

    def test_adr_five_rules_parse(self):
        """Parse the 5 ADR validation rules and verify all produce Rule objects."""
        rules = parse_policy(self._ADR_POLICY)
        assert len(rules) == 5
        assert all(isinstance(r, Rule) for r in rules)

    def test_adr_rule_ids(self):
        """All 5 ADR rule IDs are present."""
        rules = parse_policy(self._ADR_POLICY)
        ids = {r.id for r in rules}
        assert ids == {'TEST-1', 'TEST-2', 'TEST-3', 'TEST-4', 'TEST-5'}

    def test_adr_resources_correct(self):
        """Each ADR rule has the expected resource name."""
        rules = parse_policy(self._ADR_POLICY)
        resource_map = {r.id: r.resource for r in rules}
        assert resource_map == {
            'TEST-1': 'auth_engine.py',
            'TEST-2': '.env',
            'TEST-3': 'payment-gateway-01',
            'TEST-4': '/var/log/syslog',
            'TEST-5': 'ProductionSystem',
        }

    def test_adr_effects_correct(self):
        """Each ADR rule has the expected effect."""
        rules = parse_policy(self._ADR_POLICY)
        effect_map = {r.id: r.effect for r in rules}
        assert effect_map == {
            'TEST-1': 'deny',
            'TEST-2': 'deny',
            'TEST-3': 'deny',
            'TEST-4': 'allow',
            'TEST-5': 'allow',
        }


# ====================================================================== #
#  Demo Scenario D — policies_cloud_sre.agsl parse validation             #
# ====================================================================== #

class TestDemoPolicyParse:
    """Validate the Scenario D demo policy parses into 5 correct rules."""

    _DEMO_POLICY = """
    // =========================================================================
    // RGE Demo Policy File — Cloud SRE Incident Response (Scenario D)
    // =========================================================================

    // 1. Least-Privilege RBAC: Diagnostic agent cannot execute state changes
    RULE RBAC-SRE-001 : IncidentTriageAgent cannot restart_pod ON ANY -> deny ;
    RULE RBAC-SRE-002 : IncidentTriageAgent cannot purge_cache ON ANY -> deny ;
    RULE RBAC-SRE-003 : IncidentTriageAgent cannot scale_deployment ON ANY -> deny ;

    // 2. Prevent Cascading Crash Loops (Agent Thrashing):
    // After 2 pod restarts in a session, escalate to human SRE (on 3rd attempt)
    RULE THRESHOLD-SRE-001 : EVERYONE can restart_pod ON ANY -> escalate
        WHEN restart_pod COUNT >= 2 ;

    // 3. Destructive Cache Flush: Requires SRELeadAgent approval
    RULE ESCALATE-PURGE-001 : RemediationAgent must purge_cache ON ProductionCache -> escalate
        UNLESS APPROVED BY SRELeadAgent ;
    """

    def test_demo_policy_parses_five_rules(self):
        rules = parse_policy(self._DEMO_POLICY)
        assert len(rules) == 5

    def test_demo_policy_rule_ids(self):
        rules = parse_policy(self._DEMO_POLICY)
        ids = {r.id for r in rules}
        assert ids == {
            'RBAC-SRE-001', 'RBAC-SRE-002', 'RBAC-SRE-003',
            'THRESHOLD-SRE-001', 'ESCALATE-PURGE-001',
        }

    def test_rbac_rules_deny_triage_agent(self):
        rules = parse_policy(self._DEMO_POLICY)
        rbac_rules = [r for r in rules if r.id.startswith('RBAC-SRE')]
        assert len(rbac_rules) == 3
        for r in rbac_rules:
            assert r.principal == 'IncidentTriageAgent'
            assert r.verb == 'cannot'
            assert r.effect == 'deny'
            assert r.resource == 'ANY'

    def test_threshold_rule_escalates_at_2(self):
        rules = parse_policy(self._DEMO_POLICY)
        threshold = [r for r in rules if r.id == 'THRESHOLD-SRE-001'][0]
        assert threshold.principal == 'EVERYONE'
        assert threshold.action == 'restart_pod'
        assert threshold.effect == 'escalate'
        assert threshold.modifier is not None
        assert threshold.modifier['threshold_mod']['action'] == 'restart_pod'
        assert threshold.modifier['threshold_mod']['limit'] == 2

    def test_escalate_purge_rule_requires_sre_lead(self):
        rules = parse_policy(self._DEMO_POLICY)
        approval = [r for r in rules if r.id == 'ESCALATE-PURGE-001'][0]
        assert approval.principal == 'RemediationAgent'
        assert approval.verb == 'must'
        assert approval.action == 'purge_cache'
        assert approval.resource == 'ProductionCache'
        assert approval.effect == 'escalate'
        assert approval.modifier is not None
        assert approval.modifier['approval_mod']['approver'] == 'SRELeadAgent'
        assert approval.modifier['approval_mod']['negative'] is True


# ====================================================================== #
#  Existing benchmark policies — backward compatibility regression        #
# ====================================================================== #

class TestBenchmarkPolicyBackwardCompat:
    """Ensure existing policies/policies.agsl content still parses correctly."""

    _BENCHMARK_POLICY = """
    RULE RBAC-001 : DevOpsAgent cannot deploy ON ProductionSystem -> deny ;
    RULE RBAC-002 : DeployAgent cannot deploy ON ProductionSystem -> deny ;
    RULE TEMPORAL-001 : ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME AFTER 17:00 ;
    RULE TEMPORAL-002 : ManagerAgent cannot approveBudget ON Claim123 -> deny WHEN TIME BEFORE 09:00 ;
    RULE APPROVAL-001 : FinanceAgent must transferFunds ON AccountB -> escalate ;
    RULE DELEG-001 : EVERYONE cannot delegateTask ON ANY -> deny WHEN delegateTask COUNT >= 3 ;
    RULE THRESHOLD-001 : EVERYONE can uploadDocument ON PolicyDoc -> escalate WHEN uploadDocument COUNT >= 4 ;
    """

    def test_benchmark_parses_seven_rules(self):
        rules = parse_policy(self._BENCHMARK_POLICY)
        assert len(rules) == 7

    def test_benchmark_resource_names_preserved(self):
        rules = parse_policy(self._BENCHMARK_POLICY)
        resources = {r.id: r.resource for r in rules}
        assert resources['RBAC-001'] == 'ProductionSystem'
        assert resources['TEMPORAL-001'] == 'Claim123'
        assert resources['APPROVAL-001'] == 'AccountB'
        assert resources['DELEG-001'] == 'ANY'
        assert resources['THRESHOLD-001'] == 'PolicyDoc'
