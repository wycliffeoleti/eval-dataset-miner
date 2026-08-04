"""Every decision a reviewer can make, with none of the rendering.

The Streamlit app is a shell over this. Keeping the logic here is what makes the
human-in-the-loop layer testable at all — a Streamlit callback with business
logic inside it is only exercisable by clicking, and the one place a reviewer
actually touches would become the one place without tests.

Every method takes a `reviewer`. There is no overload without one.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from evalmine.classify.models import Difficulty
from evalmine.clock import Clock, SystemClock
from evalmine.core.models import SchemaError
from evalmine.curation.agreement import agreement, throughput
from evalmine.curation.models import (
    RESOLUTION,
    AgreementReport,
    EditRequest,
    LabelSnapshot,
    Review,
    ReviewAction,
    ThroughputStats,
    review_id_for,
)
from evalmine.labeling.dedup import find_near_duplicate
from evalmine.labeling.models import CaseStatus, EvalCase, ReviewItem
from evalmine.store.evalcases import EvalCaseRepository
from evalmine.store.reviews import ReviewRepository

#: Similar-case context is a *neighbour* threshold, well below the 0.92 that
#: means "duplicate". A reviewer wants cases in the same territory to compare
#: against; anything at 0.92 would already have been rejected as a duplicate and
#: never reached the queue.
NEIGHBOUR_THRESHOLD = 0.55


class CaseNotFound(Exception):
    def __init__(self, case_id: str) -> None:
        super().__init__(f"no eval case named {case_id!r}")
        self.case_id = case_id


@dataclass(frozen=True, slots=True)
class QueueEntry:
    """A queued case with everything a reviewer needs to decide without digging."""

    item: ReviewItem
    case: EvalCase
    similar: tuple[EvalCase, ...] = ()


class CurationService:
    def __init__(
        self,
        cases: EvalCaseRepository,
        reviews: ReviewRepository,
        *,
        clock: Clock | None = None,
        embedder_name: str = "",
    ) -> None:
        self._cases = cases
        self._reviews = reviews
        self._clock = clock or SystemClock()
        self._embedder_name = embedder_name

    # ------------------------------------------------------------- reading

    def queue(self, *, limit: int = 20, with_context: bool = True) -> list[QueueEntry]:
        entries: list[QueueEntry] = []
        for item in self._cases.review_queue()[:limit]:
            case = self._cases.get(item.case_id)
            if case is None:
                # A queue entry whose case vanished is stale rather than fatal.
                continue
            entries.append(
                QueueEntry(
                    item=item,
                    case=case,
                    similar=self.similar_to(case) if with_context else (),
                )
            )
        return entries

    def similar_to(self, case: EvalCase, *, limit: int = 3) -> tuple[EvalCase, ...]:
        """Neighbouring cases, for context. Empty when nothing is comparable."""
        if not self._embedder_name:
            return ()
        stored = self._cases.embeddings(self._embedder_name)
        target = next(
            (vector for case_id, vector in stored if case_id == case.case_id), None
        )
        if target is None:
            return ()

        # Everything except the case itself, then peeled off one neighbour at a
        # time so the second-closest is found rather than the closest repeatedly.
        remaining = [row for row in stored if row[0] != case.case_id]
        found: list[EvalCase] = []
        while remaining and len(found) < limit:
            neighbour = find_near_duplicate(
                target, remaining, threshold=NEIGHBOUR_THRESHOLD
            )
            if neighbour is None:
                break
            remaining = [row for row in remaining if row[0] != neighbour.case_id]
            other = self._cases.get(neighbour.case_id)
            if other is not None:
                found.append(other)
        return tuple(found)

    def explore(
        self,
        *,
        status: CaseStatus | None = None,
        difficulty: Difficulty | None = None,
        cluster_id: int | None = None,
        min_quality: int | None = None,
        limit: int | None = 50,
    ) -> list[EvalCase]:
        found = self._cases.cases(status=status, difficulty=difficulty, cluster_id=cluster_id)
        if min_quality is not None:
            found = [
                case for case in found if case.labels.expected_quality >= min_quality
            ]
        return found[:limit] if limit is not None else found

    def history(self, case_id: str) -> list[Review]:
        return self._reviews.reviews(case_id=case_id)

    def agreement(self, first: str, second: str) -> AgreementReport:
        return agreement(first, second, self._reviews.reviews())

    def throughput(self) -> tuple[ThroughputStats, ...]:
        # A case became reviewable when it was created, so the gap to its review
        # is how long it waited in the queue.
        available_at = {case.case_id: case.created_at for case in self._cases.cases()}
        return throughput(self._reviews.reviews(), available_at=available_at)

    def reviewers(self) -> list[str]:
        return self._reviews.reviewers()

    # ------------------------------------------------------------- deciding

    def approve(self, case_id: str, *, reviewer: str, note: str = "") -> Review:
        return self._decide(case_id, ReviewAction.APPROVE, reviewer=reviewer, note=note)

    def reject(self, case_id: str, *, reviewer: str, note: str = "") -> Review:
        return self._decide(case_id, ReviewAction.REJECT, reviewer=reviewer, note=note)

    def annotate(self, case_id: str, *, reviewer: str, note: str) -> Review:
        if not note.strip():
            raise SchemaError("an annotation with no note records nothing")
        return self._decide(case_id, ReviewAction.ANNOTATE, reviewer=reviewer, note=note)

    def edit(
        self, case_id: str, *, reviewer: str, change: EditRequest, note: str = ""
    ) -> Review:
        if change.is_empty:
            raise SchemaError("an edit must change something")
        return self._decide(
            case_id, ReviewAction.EDIT, reviewer=reviewer, note=note, change=change
        )

    def _decide(
        self,
        case_id: str,
        action: ReviewAction,
        *,
        reviewer: str,
        note: str = "",
        change: EditRequest | None = None,
    ) -> Review:
        case = self._cases.get(case_id)
        if case is None:
            raise CaseNotFound(case_id)

        now = self._clock.now()
        before = LabelSnapshot.of(case.labels)
        updated = case

        if change is not None:
            labels = case.labels
            if change.expected_quality is not None:
                labels = replace(labels, expected_quality=change.expected_quality)
            if change.expected_behaviour is not None:
                labels = replace(labels, expected_behaviour=change.expected_behaviour)
            updated = replace(updated, labels=labels)

        if action.resolves:
            updated = replace(updated, status=RESOLUTION[action])

        if updated is not case:
            self._cases.update(updated)
        if action.resolves:
            # A decided case leaves the queue. An annotation does not resolve
            # anything, so it deliberately does not.
            self._cases.resolve_review(case_id)

        review = Review(
            review_id=review_id_for(case_id, reviewer, now),
            case_id=case_id,
            reviewer=reviewer,
            action=action,
            at=now,
            note=note,
            before=before,
            after=LabelSnapshot.of(updated.labels),
        )
        self._reviews.record(review)
        return review
