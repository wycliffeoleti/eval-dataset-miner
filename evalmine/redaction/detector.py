"""The seam between "how PII is found" and "how it is removed".

A detector's only job is to say where sensitive text is. The engine owns
overlap resolution, placeholder rendering, and reporting, so adding an NER model
later means writing a class with one method rather than touching the engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, Protocol

from evalmine.redaction.rules import RedactionPolicy


@dataclass(frozen=True, slots=True)
class Span:
    """A half-open ``[start, end)`` region of text attributed to a rule."""

    start: int
    end: int
    rule: str

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"invalid span [{self.start}, {self.end})")

    @property
    def length(self) -> int:
        return self.end - self.start

    def overlaps(self, other: Span) -> bool:
        return self.start < other.end and other.start < self.end


class Detector(Protocol):
    def detect(self, text: str) -> Iterable[Span]:
        """Yield the regions of ``text`` that must not be stored."""
        ...


class RegexDetector:
    """Applies a :class:`RedactionPolicy`'s patterns."""

    def __init__(self, policy: RedactionPolicy) -> None:
        self._policy = policy

    def detect(self, text: str) -> Iterator[Span]:
        for rule in self._policy.active:
            for match in rule.compiled.finditer(text):
                if match.start() == match.end():
                    continue
                if not rule.accepts(match.group()):
                    continue
                yield Span(start=match.start(), end=match.end(), rule=rule.name)
