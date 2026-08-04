"""Applies detectors to text and to logs, and reports what it removed.

The engine guarantees three things the rules themselves cannot:

* **Idempotence, structurally.** Text already containing ``[REDACTED:...]``
  placeholders is protected: no candidate span may overlap one. Running the
  redactor twice is a no-op regardless of what the rule set happens to be, which
  matters because ingestion re-runs over sources that may already be clean.
* **Deterministic overlap resolution.** Longest span wins, ties broken by
  position in the policy. Without a fixed order, two rules matching the same
  region would produce different output on different runs and the fingerprint
  would stop being stable.
* **A report that is not a second copy of the PII.** Counts per field and rule,
  never the matched text.
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence

from evalmine.core.models import InteractionLog, RedactionHit, RedactionReport
from evalmine.redaction.detector import Detector, RegexDetector, Span
from evalmine.redaction.rules import DEFAULT_POLICY, RedactionPolicy

PLACEHOLDER_PATTERN = re.compile(r"\[REDACTED:[a-z0-9_]+\]")

#: The fields redacted before storage. The system prompt is included because RAG
#: prompts routinely embed retrieved customer records; treating it as
#: app-authored boilerplate is how PII reaches a store that believes it is clean.
REDACTED_FIELDS = ("system_prompt", "user_prompt", "response_text")


class Redactor:
    def __init__(
        self,
        policy: RedactionPolicy = DEFAULT_POLICY,
        detectors: Sequence[Detector] = (),
    ) -> None:
        self._policy = policy
        self._detectors: tuple[Detector, ...] = (RegexDetector(policy), *detectors)
        # Position in the policy is the tie-break for equal-length overlaps.
        # Spans from extra detectors sort after every policy rule.
        self._priority = {rule.name: index for index, rule in enumerate(policy.rules)}

    @property
    def policy_id(self) -> str:
        return self._policy.policy_id

    def redact_text(self, text: str) -> tuple[str, dict[str, int]]:
        if not text:
            return text, {}
        protected = [
            Span(start=match.start(), end=match.end(), rule="__placeholder__")
            for match in PLACEHOLDER_PATTERN.finditer(text)
        ]
        candidates: list[Span] = []
        for detector in self._detectors:
            candidates.extend(detector.detect(text))

        chosen = self._resolve(candidates, protected)
        if not chosen:
            return text, {}

        pieces: list[str] = []
        cursor = 0
        counts: dict[str, int] = {}
        for span in chosen:
            pieces.append(text[cursor : span.start])
            pieces.append(f"[REDACTED:{span.rule}]")
            counts[span.rule] = counts.get(span.rule, 0) + 1
            cursor = span.end
        pieces.append(text[cursor:])
        return "".join(pieces), counts

    def redact_log(self, log: InteractionLog) -> InteractionLog:
        cleaned: dict[str, str] = {}
        hits: list[RedactionHit] = []
        for name in REDACTED_FIELDS:
            text, counts = self.redact_text(getattr(log, name))
            cleaned[name] = text
            hits.extend(
                RedactionHit(field=name, rule=rule, count=count)
                for rule, count in sorted(counts.items())
            )
        # A clean log still gets a report. "Redacted, found nothing" and "never
        # redacted" have to be different values, or the store's refusal to hold
        # unredacted records means nothing.
        return log.redacted_with(
            system_prompt=cleaned["system_prompt"],
            user_prompt=cleaned["user_prompt"],
            response_text=cleaned["response_text"],
            report=RedactionReport(policy_id=self._policy.policy_id, hits=tuple(hits)),
        )

    def _resolve(self, candidates: Iterable[Span], protected: Sequence[Span]) -> list[Span]:
        ordered = sorted(
            candidates,
            key=lambda span: (
                span.start,
                -span.length,
                self._priority.get(span.rule, len(self._priority)),
                span.rule,
            ),
        )
        chosen: list[Span] = []
        for span in ordered:
            if any(span.overlaps(guard) for guard in protected):
                continue
            if chosen and span.start < chosen[-1].end:
                continue
            chosen.append(span)
        return chosen
