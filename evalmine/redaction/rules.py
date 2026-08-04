"""What counts as PII, as data rather than as code.

The rules are a configurable policy, not a hardcoded list, because what is
sensitive is a deployment decision: an employee-id format is PII at one company
and meaningless at another. The default set covers the structured identifiers
that actually leak into prompts.

Two deliberate omissions. Local phone numbers without a ``+`` country code are
not matched — a pattern loose enough to catch them also eats order numbers,
version strings, and timestamps, and a redactor that mangles ordinary text
destroys the eval corpus it is meant to protect. Names, addresses, and other
free-text entities are not matched either; that is what the :class:`Detector`
seam is for.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


def luhn_ok(digits: str) -> bool:
    """The Luhn checksum every payment card satisfies.

    This is what separates a card number from an order number of the same
    length. Without it the credit-card rule fires on any long digit run and
    quietly destroys legitimate text.

    Purely the checksum: card-length bounds are the rule's business, and the
    default pattern already expresses them.
    """
    stripped = [int(c) for c in digits if c.isdigit()]
    if not stripped:
        return False
    total = 0
    for index, digit in enumerate(reversed(stripped)):
        if index % 2:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


#: Extra checks a rule can apply to a candidate match before accepting it.
VALIDATORS: dict[str, Callable[[str], bool]] = {"luhn": luhn_ok}


@dataclass(frozen=True, slots=True)
class Rule:
    name: str
    pattern: str
    enabled: bool = True
    validator: str | None = None
    compiled: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z0-9_]+", self.name):
            raise ValueError(f"rule name {self.name!r} must be lowercase alphanumeric")
        try:
            compiled = re.compile(self.pattern)
        except re.error as error:
            # Fail when the policy is loaded, not halfway through a nightly run.
            raise ValueError(f"rule {self.name!r} has an invalid pattern: {error}") from None
        object.__setattr__(self, "compiled", compiled)
        if self.validator is not None and self.validator not in VALIDATORS:
            raise ValueError(f"rule {self.name!r} names an unknown validator {self.validator!r}")

    @property
    def placeholder(self) -> str:
        return f"[REDACTED:{self.name}]"

    def accepts(self, matched: str) -> bool:
        if self.validator is None:
            return True
        return VALIDATORS[self.validator](matched)


@dataclass(frozen=True, slots=True)
class RedactionPolicy:
    """An ordered rule set. Order is the tie-break for equal-length overlaps."""

    policy_id: str
    rules: tuple[Rule, ...]

    def __post_init__(self) -> None:
        if not self.policy_id.strip():
            raise ValueError("a policy must have an identifier")
        seen: set[str] = set()
        for rule in self.rules:
            if rule.name in seen:
                raise ValueError(f"duplicate rule name {rule.name!r} in policy")
            seen.add(rule.name)

    @property
    def active(self) -> tuple[Rule, ...]:
        return tuple(rule for rule in self.rules if rule.enabled)


DEFAULT_POLICY = RedactionPolicy(
    # Bump the version whenever the rule set changes: stored records carry this
    # id, and it is the only way to tell which policy produced a given record.
    policy_id="default/1",
    rules=(
        Rule(name="email", pattern=r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
        Rule(name="jwt", pattern=r"\beyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+"),
        Rule(name="aws_access_key", pattern=r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        Rule(name="api_key", pattern=r"\bsk-[A-Za-z0-9_\-]{16,}\b"),
        Rule(name="bearer_token", pattern=r"(?<=Bearer )[A-Za-z0-9._~+/=\-]{16,}"),
        # Requires the "+" country code on purpose; see the module docstring.
        Rule(name="phone", pattern=r"\+\d[\d\s().\-]{7,17}\d"),
        Rule(name="iban", pattern=r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
        Rule(name="us_ssn", pattern=r"\b\d{3}-\d{2}-\d{4}\b"),
        Rule(name="credit_card", pattern=r"\b(?:\d[ \-]?){12,18}\d\b", validator="luhn"),
        Rule(
            name="ipv4",
            pattern=r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
            r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b",
        ),
        # At least three colon-groups, so a time of day like 12:30:45 is not
        # mistaken for an address.
        Rule(
            name="ipv6",
            pattern=r"\b(?:[A-Fa-f0-9]{1,4}:){3,7}[A-Fa-f0-9]{1,4}\b"
            r"|::(?:[A-Fa-f0-9]{1,4})(?::[A-Fa-f0-9]{1,4}){0,6}",
        ),
    ),
)


def load_policy(path: str | Path) -> RedactionPolicy:
    """Read a policy from TOML.

    ```toml
    policy_id = "acme/3"

    [[rule]]
    name = "employee_id"
    pattern = "EMP-[0-9]{6}"
    ```
    """
    document = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    rules = tuple(
        Rule(
            name=entry["name"],
            pattern=entry["pattern"],
            enabled=entry.get("enabled", True),
            validator=entry.get("validator"),
        )
        for entry in document.get("rule", ())
    )
    return RedactionPolicy(policy_id=document["policy_id"], rules=rules)
