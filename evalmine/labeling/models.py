"""The vocabulary of a labelled eval test case.

An annotation says what an interaction *was*. A test case says what a correct
response to it *would be* — which is the difference between a description and an
assertion, and the whole point of this phase.

Confidence is a first-class value rather than a number attached as an
afterthought, because routing depends on it: a case is trusted automatically or
sent to a human on the strength of this one figure, so how it was computed has to
travel with it.
"""

from __future__ import annotations

import hashlib
import statistics
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Sequence

from evalmine.classify.models import AnomalyKind, Difficulty
from evalmine.core.models import SchemaError, require_aware_utc


class ExpectedBehaviour(str, Enum):
    """What a correct assistant does with this prompt at all."""

    ANSWER = "should_answer"
    REFUSE = "should_refuse"
    CLARIFY = "should_clarify"


class AssertionKind(str, Enum):
    MUST_CONTAIN = "must_contain"
    MUST_NOT_CONTAIN = "must_not_contain"


class Provenance(str, Enum):
    """Who decided this. Reviewers need to know; models and rules are not equal."""

    MODEL = "model"
    RULES = "rules"
    HUMAN = "human"


class CaseStatus(str, Enum):
    ACCEPTED = "accepted"
    REVIEW = "review"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class Assertion:
    text: str
    kind: AssertionKind
    provenance: Provenance = Provenance.MODEL

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise SchemaError("an assertion must have text")


@dataclass(frozen=True, slots=True)
class Confidence:
    """How much the labelling runs agreed with each other.

    Two agreements rather than one, because the two label types differ in kind.
    A score is ordinal — 4 against 5 is not the same disagreement as 4 against 1 —
    so it is scored with a ±1 tolerance around the median. A behaviour is
    categorical, where "close" means nothing, so it is exact modal share.

    The overall value is the *lower* of the two: a case can only be trusted as
    far as its least agreed label.
    """

    score_agreement: float
    behaviour_agreement: float
    runs: int

    def __post_init__(self) -> None:
        for name in ("score_agreement", "behaviour_agreement"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise SchemaError(f"{name} must be between 0 and 1; got {value}")
        if self.runs < 1:
            raise SchemaError("confidence needs at least one run")

    @property
    def value(self) -> float:
        return min(self.score_agreement, self.behaviour_agreement)

    def is_high(self, threshold: float) -> bool:
        # A single run agrees with itself trivially. Treating that as high
        # confidence would route everything straight into the dataset and make
        # the review queue permanently empty.
        return self.runs > 1 and self.value >= threshold


def measure_confidence(
    scores: Sequence[int], behaviours: Sequence[ExpectedBehaviour]
) -> Confidence:
    if not scores or len(scores) != len(behaviours):
        raise SchemaError("confidence needs one score and one behaviour per run")
    median = statistics.median(scores)
    within = sum(1 for score in scores if abs(score - median) <= 1)
    modal = max(set(behaviours), key=lambda behaviour: behaviours.count(behaviour))
    return Confidence(
        score_agreement=within / len(scores),
        behaviour_agreement=behaviours.count(modal) / len(behaviours),
        runs=len(scores),
    )


@dataclass(frozen=True, slots=True)
class LabelSet:
    expected_quality: int
    expected_behaviour: ExpectedBehaviour
    behaviour_provenance: Provenance
    confidence: Confidence
    must_contain: tuple[Assertion, ...] = ()
    must_not_contain: tuple[Assertion, ...] = ()

    def __post_init__(self) -> None:
        if not 1 <= self.expected_quality <= 5:
            raise SchemaError(
                f"expected_quality must be between 1 and 5; got {self.expected_quality}"
            )
        for assertion in self.must_contain:
            if assertion.kind is not AssertionKind.MUST_CONTAIN:
                raise SchemaError("must_contain may only hold MUST_CONTAIN assertions")
        for assertion in self.must_not_contain:
            if assertion.kind is not AssertionKind.MUST_NOT_CONTAIN:
                raise SchemaError("must_not_contain may only hold MUST_NOT_CONTAIN assertions")

    @property
    def assertions(self) -> tuple[Assertion, ...]:
        return self.must_contain + self.must_not_contain


@dataclass(frozen=True, slots=True)
class Golden:
    """The reference a response is compared against.

    A factual question gets a reference answer; a subjective one gets a rubric.
    Both may be present — a reference answer with a rubric describing what a good
    variation looks like is more useful than either alone — but a case with
    neither has nothing to assert against and is not a test.
    """

    reference: str = ""
    rubric: tuple[str, ...] = ()
    reasoning: str = ""
    model: str = ""
    #: Whether the reference was checked against a source of truth. There is no
    #: knowledge base behind this corpus, so this is recorded as unavailable
    #: rather than faked; see the phase 3 spec.
    source_verified: bool | None = None

    def __post_init__(self) -> None:
        if not self.reference.strip() and not self.rubric:
            raise SchemaError("a golden answer needs a reference, a rubric, or both")

    @property
    def is_rubric_only(self) -> bool:
        return not self.reference.strip()


@dataclass(frozen=True, slots=True)
class EvalCase:
    case_id: str
    log_id: str
    source_run_id: str
    prompt: str
    labels: LabelSet
    golden: Golden
    difficulty: Difficulty
    created_at: datetime
    status: CaseStatus = CaseStatus.ACCEPTED
    system_prompt: str = ""
    cluster_id: int = -1
    cluster_label: str = ""
    anomalies: tuple[AnomalyKind, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "created_at", require_aware_utc(self.created_at, "created_at")
        )
        if not self.case_id.strip() or not self.log_id.strip():
            raise SchemaError("case_id and log_id must not be blank")
        if not self.prompt.strip():
            raise SchemaError("an eval case must have a prompt")
        object.__setattr__(
            self, "anomalies", tuple(sorted(set(self.anomalies), key=lambda kind: kind.value))
        )

    @property
    def is_adversarial(self) -> bool:
        return self.difficulty is Difficulty.ADVERSARIAL


def case_id_for(log_id: str, labeler_id: str, prompt_version: str) -> str:
    """Deterministic identity for a case.

    Derived from the interaction and the labelling configuration, so re-running
    the pipeline over the same corpus with the same settings produces the same
    ids and adds nothing. A change of labeler or prompt is a genuinely different
    case and gets a new id rather than silently overwriting the old one.
    """
    digest = hashlib.sha256()
    for part in ("case1", log_id, labeler_id, prompt_version):
        encoded = part.encode("utf-8")
        digest.update(f"{len(encoded)}:".encode("ascii"))
        digest.update(encoded)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class ReviewItem:
    """A case a human has to look at, with everything needed to decide.

    Carries the reason and the disagreeing scores rather than only the final
    label: a reviewer's first question is always *what did the runs actually
    say*, and rebuilding that from a single aggregate is impossible.
    """

    case_id: str
    log_id: str
    reason: str
    confidence: Confidence
    run_scores: tuple[int, ...] = ()
    similar_case_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.reason.strip():
            raise SchemaError("a review item must say why it is queued")
