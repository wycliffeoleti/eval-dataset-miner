"""The vocabulary of human review.

One rule is enforced by the signature rather than by convention: **no
unattributed action**. A `Review` cannot be constructed without a reviewer, and
`CurationService` has no method that omits one. A dataset where nobody can tell
who approved what is not auditable, and auditability is the entire justification
for a review queue existing.

Reviews are append-only. An edit updates the case *and* records what it changed,
because agreement between two reviewers is computed from each one's own
judgement — overwriting would destroy the input the metric runs on.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from evalmine.core.models import SchemaError, require_aware_utc
from evalmine.labeling.models import CaseStatus, ExpectedBehaviour, LabelSet


class ReviewAction(str, Enum):
    APPROVE = "approve"
    EDIT = "edit"
    REJECT = "reject"
    #: A note without a verdict. Does not resolve the queue entry: leaving a
    #: comment is not the same as deciding, and treating it as one would empty
    #: the queue without anything having been settled.
    ANNOTATE = "annotate"

    @property
    def resolves(self) -> bool:
        return self is not ReviewAction.ANNOTATE

    @property
    def is_verdict(self) -> bool:
        """Whether this action expresses a judgement two reviewers could differ on."""
        return self in (ReviewAction.APPROVE, ReviewAction.EDIT, ReviewAction.REJECT)


@dataclass(frozen=True, slots=True)
class LabelSnapshot:
    """What the labels were at a moment, small enough to store on every review."""

    expected_quality: int
    expected_behaviour: str
    must_contain: int
    must_not_contain: int

    @classmethod
    def of(cls, labels: LabelSet) -> LabelSnapshot:
        return cls(
            expected_quality=labels.expected_quality,
            expected_behaviour=labels.expected_behaviour.value,
            must_contain=len(labels.must_contain),
            must_not_contain=len(labels.must_not_contain),
        )


@dataclass(frozen=True, slots=True)
class Review:
    review_id: str
    case_id: str
    reviewer: str
    action: ReviewAction
    at: datetime
    note: str = ""
    before: LabelSnapshot | None = None
    after: LabelSnapshot | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "at", require_aware_utc(self.at, "at"))
        if not self.reviewer.strip():
            # There is no overload without a reviewer, so an unattributed review
            # cannot be written by accident.
            raise SchemaError("a review must name its reviewer")
        if not self.case_id.strip() or not self.review_id.strip():
            raise SchemaError("review_id and case_id must not be blank")
        if self.action is ReviewAction.ANNOTATE and not self.note.strip():
            raise SchemaError("an annotation with no note records nothing")
        if self.action is ReviewAction.EDIT and (self.before is None or self.after is None):
            raise SchemaError("an edit must record what it changed")

    @property
    def changed(self) -> bool:
        return self.before is not None and self.after is not None and self.before != self.after


def review_id_for(case_id: str, reviewer: str, at: datetime) -> str:
    """Deterministic id, so replaying the same action does not duplicate it."""
    digest = hashlib.sha256()
    for part in ("review1", case_id, reviewer, at.isoformat()):
        encoded = part.encode("utf-8")
        digest.update(f"{len(encoded)}:".encode("ascii"))
        digest.update(encoded)
    return digest.hexdigest()[:32]


#: What a resolved review does to the case it settled.
RESOLUTION: dict[ReviewAction, CaseStatus] = {
    ReviewAction.APPROVE: CaseStatus.ACCEPTED,
    ReviewAction.EDIT: CaseStatus.ACCEPTED,
    ReviewAction.REJECT: CaseStatus.REJECTED,
}


@dataclass(frozen=True, slots=True)
class AgreementReport:
    """How much two reviewers agreed, corrected for agreeing by chance.

    Both figures are reported because the gap between them is the interesting
    number. Two reviewers who each approve almost everything agree ~90% of the
    time while agreeing on nothing informative; κ says so and the percentage
    does not.
    """

    reviewers: tuple[str, str]
    overlapping: int
    raw_agreement: float | None = None
    cohen_kappa: float | None = None
    #: Why κ could not be computed, when it could not.
    kappa_note: str = ""

    @property
    def measurable(self) -> bool:
        return self.overlapping > 0


@dataclass(frozen=True, slots=True)
class ThroughputStats:
    reviewer: str
    reviews: int
    resolved: int
    by_action: tuple[tuple[str, int], ...] = ()
    median_seconds_to_review: float | None = None


@dataclass(frozen=True, slots=True)
class EditRequest:
    """A proposed change. ``None`` means "leave this as it was"."""

    expected_quality: int | None = None
    expected_behaviour: ExpectedBehaviour | None = None

    def __post_init__(self) -> None:
        if self.expected_quality is not None and not 1 <= self.expected_quality <= 5:
            raise SchemaError("expected_quality must be between 1 and 5")

    @property
    def is_empty(self) -> bool:
        return self.expected_quality is None and self.expected_behaviour is None
