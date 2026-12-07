"""
Shared boundary definitions for the Runtime Governance Engine.

All types in this package are owned collectively by all team members.
Changes require consensus from all three members before merging.
"""

from .exceptions import (
    ContextBuildError,
    EnforcementError,
    GovernanceError,
    PolicyLoadError,
    ValidationError,
)
from .models import (
    GovernanceContext,
    PolicyDecision,
    PolicyEngineProtocol,
    PolicyQuery,
    make_default_context,
)

__all__ = [
    # Exceptions
    'GovernanceError',
    'ValidationError',
    'PolicyLoadError',
    'ContextBuildError',
    'EnforcementError',
    # Data models
    'GovernanceContext',
    'PolicyQuery',
    'PolicyDecision',
    'PolicyEngineProtocol',
    'make_default_context',
]

