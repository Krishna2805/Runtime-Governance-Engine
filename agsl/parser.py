"""
AGSL parser — transforms AGSL policy text into ``list[Rule]``.

Public API:
    parse_policy(text: str) -> list[Rule]

Custom exceptions:
    AGSLParseError   — syntax errors (includes line number).
    AGSLSemanticError — semantic errors (e.g., unknown modifier keyword).

Strictly no file I/O in this module.

OWNERSHIP: Member 1 (Language Track).
"""

from __future__ import annotations

import pathlib
from typing import Any

from lark import Lark, Transformer, UnexpectedInput
from lark.exceptions import VisitError

from agsl.rules import Rule
from shared.exceptions import PolicyLoadError


# ======================================================================
# Custom exceptions
# ======================================================================

class AGSLParseError(PolicyLoadError):
    """Raised for AGSL syntax errors (malformed grammar).

    Includes the line number where the error was detected.
    """

    def __init__(self, message: str, line: int | None = None) -> None:
        self.line = line
        if line is not None:
            message = f"Line {line}: {message}"
        super().__init__(message)


class AGSLSemanticError(PolicyLoadError):
    """Raised for AGSL semantic errors (valid syntax, invalid meaning).

    Examples: duplicate rule IDs, unknown modifier fields.
    """

    def __init__(self, message: str, line: int | None = None) -> None:
        self.line = line
        if line is not None:
            message = f"Line {line}: {message}"
        super().__init__(message)


# ======================================================================
# Grammar loader (the .lark file sits next to this module)
# ======================================================================

_GRAMMAR_PATH = pathlib.Path(__file__).with_name("grammar.lark")

_parser = Lark(
    _GRAMMAR_PATH.read_text(encoding="utf-8"),
    parser="lalr",
    propagate_positions=True,
)


# ======================================================================
# Verb → effect mapping for semantic validation
# ======================================================================

_VERB_EFFECT_MAP: dict[str, set[str]] = {
    "can":    {"allow", "escalate"},
    "cannot": {"deny"},
    "must":   {"escalate"},
}


# ======================================================================
# Lark Transformer → list[Rule]
# ======================================================================

class _AGSLTransformer(Transformer):
    """Convert a Lark parse tree into a flat list of :class:`Rule` objects."""

    # ---- top level ---------------------------------------------------

    def start(self, items: list[Rule]) -> list[Rule]:
        # Semantic check: duplicate rule IDs
        seen: dict[str, int] = {}
        for rule in items:
            if rule.id in seen:
                raise AGSLSemanticError(
                    f"Duplicate rule ID '{rule.id}'"
                )
            seen[rule.id] = 1
        return items

    # ---- rule --------------------------------------------------------

    def rule(self, items: list[Any]) -> Rule:
        rule_id = str(items[0])            # RULE_ID token
        principal: str = items[1]
        verb: str = items[2]
        action: str = items[3]
        resource: str = items[4]
        effect: str = items[5]
        modifiers: list[dict] = items[6:]  # 0 or more modifier dicts

        # Semantic: verb / effect compatibility
        allowed_effects = _VERB_EFFECT_MAP.get(verb, set())
        if effect not in allowed_effects:
            line = items[0].line if hasattr(items[0], "line") else None
            raise AGSLSemanticError(
                f"Verb '{verb}' is incompatible with effect '{effect}' "
                f"in rule '{rule_id}'. "
                f"Allowed effects for '{verb}': {sorted(allowed_effects)}",
                line=line,
            )

        # Merge modifier dicts into a single dict (or None).
        # Deep-merge so that e.g. two temporal_mod clauses
        # (AFTER + BEFORE) combine into one temporal_mod dict.
        # Reject true duplicates (e.g. two approval_mod, two thresholds,
        # or two AFTER clauses).
        merged_modifier: dict | None = None
        if modifiers:
            merged_modifier = {}
            for mod in modifiers:
                for key, val in mod.items():
                    if key in merged_modifier and isinstance(val, dict):
                        # Deep-merge for temporal_mod (AFTER + BEFORE),
                        # but reject overlapping sub-keys.
                        overlap = set(merged_modifier[key]) & set(val)
                        if overlap:
                            line = items[0].line if hasattr(items[0], "line") else None
                            raise AGSLSemanticError(
                                f"Duplicate modifier clause in rule '{rule_id}': "
                                f"'{key}' sub-key(s) {sorted(overlap)} specified more than once",
                                line=line,
                            )
                        merged_modifier[key].update(val)
                    elif key in merged_modifier:
                        line = items[0].line if hasattr(items[0], "line") else None
                        raise AGSLSemanticError(
                            f"Duplicate modifier clause in rule '{rule_id}': "
                            f"'{key}' specified more than once",
                            line=line,
                        )
                    else:
                        merged_modifier[key] = val

        # Semantic: reject effect == "allow" with UNLESS APPROVED BY
        if effect == "allow" and merged_modifier and "approval_mod" in merged_modifier:
            if merged_modifier["approval_mod"].get("negative"):
                line = items[0].line if hasattr(items[0], "line") else None
                raise AGSLSemanticError(
                    f"Effect 'allow' cannot be combined with 'UNLESS APPROVED BY' in rule '{rule_id}'",
                    line=line,
                )

        return Rule(
            id=rule_id,
            principal=principal,
            verb=verb,
            action=action,
            resource=resource,
            effect=effect,
            modifier=merged_modifier,
        )

    # ---- principal ---------------------------------------------------

    def principal_everyone(self, _items: list) -> str:
        return "EVERYONE"

    def principal_named(self, items: list) -> str:
        return str(items[0])

    # ---- verb --------------------------------------------------------

    def verb_can(self, _items: list) -> str:
        return "can"

    def verb_cannot(self, _items: list) -> str:
        return "cannot"

    def verb_must(self, _items: list) -> str:
        return "must"

    # ---- action / resource -------------------------------------------

    def action(self, items: list) -> str:
        return str(items[0])

    def resource_any(self, _items: list) -> str:
        return "ANY"

    def resource_named(self, items: list) -> str:
        return str(items[0])

    # ---- effect ------------------------------------------------------

    def effect_allow(self, _items: list) -> str:
        return "allow"

    def effect_deny(self, _items: list) -> str:
        return "deny"

    def effect_escalate(self, _items: list) -> str:
        return "escalate"

    # ---- modifiers ---------------------------------------------------

    def modifier(self, items: list) -> dict:
        return items[0]

    def approval_mod(self, items: list) -> dict:
        return items[0]

    def when_approved_by(self, items: list) -> dict:
        approver = str(items[0])
        return {"approval_mod": {"approver": approver}}

    def unless_approved_by(self, items: list) -> dict:
        approver = str(items[0])
        return {"approval_mod": {"approver": approver, "negative": True}}

    def threshold_mod(self, items: list) -> dict:
        action_name = str(items[0])
        limit = int(items[1])
        return {"threshold_mod": {"action": action_name, "limit": limit}}

    def temporal_mod(self, items: list) -> dict:
        return items[0]

    def temporal_after(self, items: list) -> dict:
        time_str = str(items[0])
        return {"temporal_mod": {"after": time_str}}

    def temporal_before(self, items: list) -> dict:
        time_str = str(items[0])
        return {"temporal_mod": {"before": time_str}}


_transformer = _AGSLTransformer()


# ======================================================================
# Public API
# ======================================================================

def parse_policy(text: str) -> list[Rule]:
    """Parse AGSL policy text and return a list of :class:`Rule` objects.

    Parameters
    ----------
    text:
        The AGSL policy source code (one or more rules).

    Returns
    -------
    list[Rule]
        A list of validated Rule dataclass instances.

    Raises
    ------
    AGSLParseError
        If the text contains syntax errors.
    AGSLSemanticError
        If the text contains semantic errors (e.g., verb/effect mismatch).
    """
    try:
        tree = _parser.parse(text)
    except UnexpectedInput as exc:
        line = getattr(exc, "line", None)
        raise AGSLParseError(
            f"Syntax error: {exc}",
            line=line,
        ) from exc

    try:
        return _transformer.transform(tree)
    except VisitError as exc:
        # Lark wraps exceptions from transformer methods in VisitError.
        # Unwrap our custom exceptions so callers see the right type.
        if isinstance(exc.orig_exc, (AGSLSemanticError, AGSLParseError)):
            raise exc.orig_exc from exc
        raise  # pragma: no cover

