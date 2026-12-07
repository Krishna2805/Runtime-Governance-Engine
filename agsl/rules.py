from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Optional

if TYPE_CHECKING:
    from shared.models import PolicyDecision, PolicyQuery


@dataclass
class Rule:
    id: str
    principal: str
    verb: Literal['can', 'cannot', 'must']
    action: str
    resource: str
    effect: Literal['allow', 'deny', 'escalate']
    modifier: Optional[dict] = None

    # ------------------------------------------------------------------ #
    #  Matching                                                          #
    # ------------------------------------------------------------------ #

    def matches(self, query: 'PolicyQuery') -> bool:
        """Return True when this rule applies to *query*.

        Checks are performed in order:
        1. Principal – exact match **or** the wildcard ``'EVERYONE'``.
        2. Action   – exact match.
        3. Resource – exact match **or** the wildcard ``'ANY'``.
        4. Modifiers (if present) – all must pass for the rule to match.
        """
        # --- principal ---
        if self.principal != 'EVERYONE' and self.principal != query.agent_id:
            return False

        # --- action ---
        if self.action != query.action:
            return False

        # --- resource ---
        if self.resource != 'ANY' and self.resource != query.resource:
            # Conservative matching: when query resource is unspecified ('ANY'),
            # deny and escalate rules conservatively match all resource scopes.
            # Allow rules only match when their own scope is 'ANY'.
            if not (query.resource == 'ANY' and self.effect in ('deny', 'escalate')):
                return False

        # --- modifiers ---
        if self.modifier:
            if not self._check_modifiers(query):
                return False

        return True

    # ------------------------------------------------------------------ #
    #  Decision                                                          #
    # ------------------------------------------------------------------ #

    def decision(self, query: 'PolicyQuery') -> 'PolicyDecision':
        """Build a :class:`PolicyDecision` from this rule."""
        from shared.models import PolicyDecision

        return PolicyDecision(
            decision=self.effect,
            policy_ids=[self.id],
            message=f"Rule {self.id}: {self.effect} {query.action} on {query.resource}",
        )

    # ------------------------------------------------------------------ #
    #  Modifier helpers (private)                                        #
    # ------------------------------------------------------------------ #

    def _check_modifiers(self, query: 'PolicyQuery') -> bool:
        """Evaluate every modifier in ``self.modifier``.

        All present modifiers must pass for the overall check to succeed.
        """
        mod = self.modifier
        if mod is None:
            return True

        if 'approval_mod' in mod:
            if not self._check_approval(query, mod['approval_mod']):
                return False

        if 'threshold_mod' in mod:
            if not self._check_threshold(query, mod['threshold_mod']):
                return False

        if 'temporal_mod' in mod:
            if not self._check_temporal(query, mod['temporal_mod']):
                return False

        return True

    # -- approval ------------------------------------------------------ #

    @staticmethod
    def _check_approval(query: 'PolicyQuery', approval_mod: dict) -> bool:
        """``approval_mod`` has the shape ``{"approver": "<name>"}`` or
        ``{"approver": "<name>", "negative": True}``.

        The rule matches only when
        ``query.context['approval_state'][<name>]`` is truthy (for positive),
        or falsy (for negative).
        """
        approver: str = approval_mod['approver']
        approval_state = query.context.get('approval_state', {})
        is_approved = bool(approval_state.get(approver, False))
        if approval_mod.get('negative', False):
            return not is_approved
        return is_approved

    # -- threshold ----------------------------------------------------- #

    @staticmethod
    def _check_threshold(query: 'PolicyQuery', threshold_mod: dict) -> bool:
        """``threshold_mod`` has the shape ``{"action": "<act>", "limit": <int>}``.

        The rule matches only when
        ``query.context['action_counts'][<act>] >= <limit>``.
        """
        act: str = threshold_mod['action']
        limit: int = threshold_mod['limit']
        action_counts = query.context.get('action_counts', {})
        return action_counts.get(act, 0) >= limit

    # -- temporal ------------------------------------------------------ #

    @staticmethod
    def _check_temporal(query: 'PolicyQuery', temporal_mod: dict) -> bool:
        """``temporal_mod`` may contain ``after`` and/or ``before`` keys,
        each an ``HH:MM`` string.

        The check uses ``query.context['timestamp'].time()`` — **never**
        ``datetime.now()``.

        * ``after``  → timestamp must be **>=** the given time.
        * ``before`` → timestamp must be **<**  the given time.

        When both bounds are present:
        * If ``after < before`` (normal window, e.g. 09:00–17:00):
          conjunction — both must hold.
        * If ``after >= before`` (midnight-crossing, e.g. 22:00–06:00):
          disjunction — ``current >= after OR current < before``.

        When only one bound is present, it is evaluated alone.
        """
        ts: datetime.datetime = query.context['timestamp']
        if query.context.get('strict_utc', False) or query.context.get('strict_utc_temporal', False):
            if ts.tzinfo is None:
                raise ValueError("Naive timestamp rejected under strict_utc temporal policy")
            current_time: datetime.time = ts.astimezone(datetime.timezone.utc).time()
        else:
            current_time: datetime.time = ts.time()

        has_after = 'after' in temporal_mod
        has_before = 'before' in temporal_mod

        if has_after and has_before:
            after_time = datetime.time.fromisoformat(temporal_mod['after'])
            before_time = datetime.time.fromisoformat(temporal_mod['before'])
            if after_time >= before_time:
                # Midnight-crossing: disjunction
                return current_time >= after_time or current_time < before_time
            else:
                # Normal window: conjunction
                return current_time >= after_time and current_time < before_time

        if has_after:
            after_time = datetime.time.fromisoformat(temporal_mod['after'])
            if current_time < after_time:
                return False

        if has_before:
            before_time = datetime.time.fromisoformat(temporal_mod['before'])
            if current_time >= before_time:
                return False

        return True
