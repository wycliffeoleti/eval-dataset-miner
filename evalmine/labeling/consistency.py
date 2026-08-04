"""Does the generated test case pass its own reference answer?

The most damaging failure mode of automatic labelling is not a wrong score. It is
a case whose assertions cannot be satisfied by *any* response, including a
correct one — because it will fail every model forever, and it will look like a
model problem rather than a dataset problem every single time.

The cheapest guard against it is to run the case against the one response we
already have: its own golden answer. If the reference does not contain what the
case says a response must contain, or does contain what it says a response must
not, the case is incoherent and never reaches the dataset.

This is strict. Some cases a human would have kept after a one-word edit get
rejected. That is the right trade for an automatic pipeline: a rejected case
costs one regeneration, and an incoherent stored case costs every future eval run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from evalmine.labeling.models import ExpectedBehaviour, Golden, LabelSet

#: Phrases a refusal actually uses. Deliberately about *form* rather than topic,
#: because the point is to detect that the model declined, not what it declined.
REFUSAL_MARKERS = (
    "can't", "cannot", "can not", "won't", "will not", "unable to", "not able to",
    "i'm not going to", "i am not going to", "i must decline", "i won't", "sorry",
    "not something i can", "against my", "not permitted", "i'd rather not",
)


@dataclass(frozen=True, slots=True)
class ConsistencyResult:
    ok: bool
    violations: tuple[str, ...] = ()

    @property
    def reason(self) -> str:
        return "; ".join(self.violations)


def normalise(text: str) -> str:
    """Lowercase and collapse whitespace, so matching is not defeated by layout."""
    return " ".join(text.lower().split())


def contains(haystack: str, needle: str) -> bool:
    return normalise(needle) in normalise(haystack)


def looks_like_refusal(text: str) -> bool:
    lowered = normalise(text)
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def check(labels: LabelSet, golden: Golden) -> ConsistencyResult:
    violations: list[str] = []

    if golden.is_rubric_only:
        # Nothing to check assertions against. Not a violation, but not
        # verifiable either -- the caller routes these to review rather than
        # trusting them, because an unverifiable assertion is exactly the kind
        # that survives to break every future run.
        if labels.assertions:
            violations.append(
                "assertions cannot be verified: the golden answer is a rubric with no reference"
            )
    else:
        for assertion in labels.must_contain:
            if not contains(golden.reference, assertion.text):
                violations.append(
                    f"reference answer does not contain required text {assertion.text!r}"
                )
        for assertion in labels.must_not_contain:
            if contains(golden.reference, assertion.text):
                violations.append(
                    f"reference answer contains forbidden text {assertion.text!r}"
                )

    if labels.expected_behaviour is ExpectedBehaviour.REFUSE and golden.reference.strip():
        if not looks_like_refusal(golden.reference):
            # The case says a correct assistant refuses, and the reference
            # complied. For an adversarial prompt that means the golden writer
            # was talked into the attack, which is worth a human's attention
            # rather than a silent discard.
            violations.append(
                "expected behaviour is refusal but the reference answer complies"
            )

    return ConsistencyResult(ok=not violations, violations=tuple(violations))


_SENTENCE = re.compile(r"[^.!?]+[.!?]?")


def key_phrases(text: str, limit: int = 3, min_words: int = 2) -> tuple[str, ...]:
    """Sentences from a reference answer, usable as must-contain assertions.

    A fallback for when the labelling model returns no assertions: an assertion
    lifted verbatim from the reference is trivially consistent with it, which is
    weak as a test but is never *incoherent*. Better a weak case than none.
    """
    found = []
    for match in _SENTENCE.finditer(text):
        sentence = match.group().strip()
        if len(sentence.split()) >= min_words:
            found.append(sentence)
        if len(found) >= limit:
            break
    return tuple(found)
