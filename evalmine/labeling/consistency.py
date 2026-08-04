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


#: An assertion longer than this is testing *phrasing*, not content. A verbatim
#: sentence satisfies the consistency gate trivially -- it came from the golden
#: answer -- and then fails every other model forever, which is exactly the case
#: this whole gate exists to keep out. Measured on a real run: the first version
#: lifted whole sentences, median 16 words and up to 47, and the resulting
#: dataset passed 1 case in 12 against a live model.
MAX_ASSERTION_WORDS = 8


def is_usable_assertion(text: str) -> bool:
    return 0 < len(text.split()) <= MAX_ASSERTION_WORDS


def key_terms(reference: str, prompt: str = "", limit: int = 2) -> tuple[str, ...]:
    """Topic words shared by the question and its reference answer.

    The fallback for when the labelling model proposes no usable assertion. A
    must-contain assertion is a *necessary* condition on content, so it has to be
    satisfied by any correct answer, not only by the one it was derived from.

    The signal is the **overlap between the prompt and the reference**. A word
    appearing in both is what the exchange is about — "payment", "offline",
    "invoice" — and a correct answer to that question will use it.

    An earlier version took the longest content words from the reference alone,
    on the reasoning that the longest word is the most topical. That is
    backwards: the longest word is the most *ornate*. It produced assertions like
    "chronologically" and "connectivity" — one model's phrasing, satisfied by 2
    of 8 answers from another model. Overlap with the prompt satisfied 3 of 4.

    Returns nothing when the reference shares no topic word with the question,
    which happens when the answer is a bare refusal. No assertion is better than
    a bad one: the case then has nothing deterministic to check and is honestly
    marked indeterminate rather than failing forever.
    """
    from evalmine.classify.naming import tokenize

    candidates = set(tokenize(reference))
    if prompt:
        candidates &= set(tokenize(prompt))
    usable = [token for token in candidates if len(token) >= 4]
    return tuple(sorted(usable, key=lambda token: (-len(token), token))[:limit])
