"""Policy evaluation engine.

The :class:`PolicyEngine` evaluates a :class:`~shared.models.PolicyQuery`
against a hardcoded ``list[Rule]`` (no parser involved — Step 1A).
"""

from __future__ import annotations

import threading
from collections import defaultdict

from agsl.rules import Rule
from shared.models import PolicyDecision, PolicyQuery


class PolicyEngine:
    """Evaluate queries against an ordered set of AGSL rules.

    Rules are indexed by ``(action, resource)`` for fast lookup.  The
    special resource ``'ANY'`` is stored under a secondary index so that
    wildcard rules are always considered.

    Priority order (strict): **deny > escalate > allow**.
    Default (no matching rule): **allow**.
    On unexpected exception: **fail-close deny**.
    """

    # Map effect names to a numeric priority (higher = wins).
    _PRIORITY: dict[str, int] = {
        'allow': 0,
        'escalate': 1,
        'deny': 2,
    }

    # ------------------------------------------------------------------ #
    #  Construction / reload                                             #
    # ------------------------------------------------------------------ #

    def __init__(self, rules: list[Rule], default_decision: str = "allow") -> None:
        self._lock = threading.Lock()
        self._rules: list[Rule] = list(rules)
        self.default_decision: str = default_decision
        self._build_index(rules)

    @property
    def rules(self) -> list[Rule]:
        """Return a copy of the currently active rules list."""
        with self._lock:
            return list(self._rules)

    def reload(self, rules: list[Rule]) -> None:
        """Atomically replace the active ruleset."""
        with self._lock:
            self._rules = list(rules)
            self._build_index(rules)

    def governs(self, principal: str, action: str) -> bool:
        """Determine whether the engine governs a given principal and action.

        Returns True if some rule indexed for `action` applies to `principal`
        (matching either the explicit principal name or 'EVERYONE').
        Always returns True when `default_decision == 'deny'`.
        """
        if self.default_decision == "deny":
            return True
        with self._lock:
            for (act, _), r_list in self._index.items():
                if act == action:
                    for r in r_list:
                        if r.principal in (principal, "EVERYONE"):
                            return True
        return False

    def _build_index(self, rules: list[Rule]) -> None:
        """Build the internal ``(action, resource) -> list[Rule]`` index.

        Rules whose resource is ``'ANY'`` are stored under the key
        ``(action, 'ANY')`` so they can be included for every resource
        lookup.
        """
        index: dict[tuple[str, str], list[Rule]] = defaultdict(list)
        for rule in rules:
            index[(rule.action, rule.resource)].append(rule)
        # Store as a plain dict to avoid accidental auto-vivification.
        self._index: dict[tuple[str, str], list[Rule]] = dict(index)

    # ------------------------------------------------------------------ #
    #  Evaluation                                                        #
    # ------------------------------------------------------------------ #

    def check(self, query: PolicyQuery) -> PolicyDecision:
        """Evaluate *query* against all matching rules.

        Returns the highest-priority :class:`PolicyDecision` among
        matches.  If no rule matches, a default **allow** is returned.
        If any unexpected exception is raised during evaluation, a
        **fail-close deny** is returned.
        """
        try:
            return self._evaluate(query)
        except Exception as exc:
            return PolicyDecision(
                decision='deny',
                policy_ids=[],
                message=f"Fail-close: unexpected error during evaluation — {exc}",
            )

    def _evaluate(self, query: PolicyQuery) -> PolicyDecision:
        """Core matching loop (called inside the exception guard)."""
        with self._lock:
            index = dict(self._index)  # shallow copy under lock

        # Candidate rules: exact (action, resource) + wildcard (action, 'ANY')
        candidates: list[Rule] = []
        if query.resource == 'ANY':
            # Unspecified resource: check all rules matching query.action
            # Deny and escalate rules match conservatively regardless of resource scope.
            # Allow rules only match when their own scope is 'ANY'.
            for (act, res), r_list in index.items():
                if act == query.action:
                    for r in r_list:
                        if res == 'ANY' or r.effect in ('deny', 'escalate'):
                            candidates.append(r)
        else:
            candidates.extend(index.get((query.action, query.resource), []))
            candidates.extend(index.get((query.action, 'ANY'), []))

        best: PolicyDecision | None = None
        best_priority: int = -1
        best_specificity: int = -1

        for rule in candidates:
            if rule.matches(query):
                dec = rule.decision(query)
                pri = self._PRIORITY.get(dec.decision, 0)
                # Specificity score S(r) = w_s + w_r (Eq. 2)
                # w_s = 2 for explicit agent, 1 for EVERYONE
                # w_r = 2 for explicit resource, 1 for ANY
                w_s = 1 if rule.principal == 'EVERYONE' else 2
                w_r = 1 if rule.resource == 'ANY' else 2
                spec = w_s + w_r

                # Maximizing (priority, specificity) (Eq. 3)
                if (pri, spec) > (best_priority, best_specificity):
                    best = dec
                    best_priority = pri
                    best_specificity = spec
                    if pri == 2 and spec == 4:  # deny with maximal specificity (explicit agent & resource)
                        return best

        if best is not None:
            return best

        # Default decision when nothing matches.
        return PolicyDecision(
            decision=self.default_decision,
            policy_ids=[],
            message=f'Default: no matching rule — {self.default_decision}',
        )
