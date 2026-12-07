"""
Custom exception hierarchy for the Runtime Governance Engine.

A well-defined exception hierarchy serves two purposes:
1. Callers can catch specific error categories (e.g., catch only
   ValidationError without swallowing PolicyLoadError).
2. It demonstrates software engineering maturity in an academic
   paper / guide review — generic Exception usage is a red flag.

OWNERSHIP: This file is owned by ALL team members.
All governance-related exceptions should be subclasses of GovernanceError.
"""


class GovernanceError(Exception):
    """
    Base exception for all Runtime Governance Engine errors.

    All custom exceptions in the RGE inherit from this class,
    allowing callers to catch all governance-related errors with
    a single except clause when appropriate:

        try:
            engine.check(query)
        except GovernanceError as e:
            log_and_fail_close(e)
    """
    pass


class ValidationError(GovernanceError):
    """
    Raised when input validation fails on a shared data structure.

    Examples:
        - PolicyQuery.agent_id is an empty string
        - PolicyDecision.decision is not one of 'allow'/'deny'/'escalate'
        - GovernanceContext.risk_score is outside [0.0, 100.0]
        - Unknown keys passed to make_default_context()
    """
    pass


class PolicyLoadError(GovernanceError):
    """
    Raised when a policy file cannot be loaded or parsed.

    Examples:
        - YAML file not found or not readable
        - AGSL parse error (malformed grammar)
        - AGSL semantic error (unknown modifier keyword)
    """
    pass


class ContextBuildError(GovernanceError):
    """
    Raised when the governance context cannot be constructed
    from the AutoGen message data.

    Examples:
        - MessageContext is missing expected fields
        - FunctionCall.arguments cannot be parsed as JSON
        - Required context data (sender ID) is absent
    """
    pass


class EnforcementError(GovernanceError):
    """
    Raised when a policy decision cannot be enforced.

    Examples:
        - Unknown decision type returned by PolicyEngine
        - Supervisor notification fails during escalation
        - ToolException cannot be constructed (API mismatch)
    """
    pass
