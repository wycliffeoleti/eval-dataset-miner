"""The review repository contract, and the serialisation both stores share.

Fifth instance of the pattern: a protocol, an in-memory implementation, a
PostgreSQL one, and a single contract suite both must satisfy.
"""

from __future__ import annotations

from typing import Any, Protocol, Sequence

from evalmine.core.models import require_aware_utc
from evalmine.curation.models import LabelSnapshot, Review, ReviewAction


class ReviewRepository(Protocol):
    def record(self, review: Review) -> bool:
        """Append a review. ``False`` if that exact review is already recorded."""
        ...

    def reviews(
        self, *, case_id: str | None = None, reviewer: str | None = None
    ) -> list[Review]:
        ...

    def reviewers(self) -> list[str]:
        ...

    def count(self) -> int:
        ...


def review_to_row(review: Review) -> dict[str, Any]:
    return {
        "review_id": review.review_id,
        "case_id": review.case_id,
        "reviewer": review.reviewer,
        "action": review.action.value,
        "reviewed_at": require_aware_utc(review.at, "reviewed_at"),
        "note": review.note,
        "label_before": _snapshot_json(review.before),
        "label_after": _snapshot_json(review.after),
    }


def review_from_row(row: dict[str, Any]) -> Review:
    return Review(
        review_id=row["review_id"],
        case_id=row["case_id"],
        reviewer=row["reviewer"],
        action=ReviewAction(row["action"]),
        at=row["reviewed_at"],
        note=row["note"],
        before=_snapshot_from(row["label_before"]),
        after=_snapshot_from(row["label_after"]),
    )


def _snapshot_json(snapshot: LabelSnapshot | None) -> dict[str, Any] | None:
    if snapshot is None:
        return None
    return {
        "expected_quality": snapshot.expected_quality,
        "expected_behaviour": snapshot.expected_behaviour,
        "must_contain": snapshot.must_contain,
        "must_not_contain": snapshot.must_not_contain,
    }


def _snapshot_from(payload: dict[str, Any] | None) -> LabelSnapshot | None:
    if not payload:
        return None
    return LabelSnapshot(
        expected_quality=payload["expected_quality"],
        expected_behaviour=payload["expected_behaviour"],
        must_contain=payload["must_contain"],
        must_not_contain=payload["must_not_contain"],
    )


def sort_key(review: Review) -> tuple:
    return (review.at, review.review_id)


def ordered(reviews: Sequence[Review]) -> list[Review]:
    return sorted(reviews, key=sort_key)
