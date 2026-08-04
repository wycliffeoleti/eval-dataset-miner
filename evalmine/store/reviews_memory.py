"""In-memory review repository."""

from __future__ import annotations

from typing import Any

from evalmine.curation.models import Review
from evalmine.store.reviews import ordered, review_from_row, review_to_row


class MemoryReviewRepository:
    def __init__(self) -> None:
        self._rows: dict[str, dict[str, Any]] = {}

    def record(self, review: Review) -> bool:
        if review.review_id in self._rows:
            # Replaying the same action is a no-op rather than a duplicate: a
            # double-clicked approve button must not look like two reviews.
            return False
        self._rows[review.review_id] = review_to_row(review)
        return True

    def reviews(
        self, *, case_id: str | None = None, reviewer: str | None = None
    ) -> list[Review]:
        found = [
            review_from_row(row)
            for row in self._rows.values()
            if (case_id is None or row["case_id"] == case_id)
            and (reviewer is None or row["reviewer"] == reviewer)
        ]
        return ordered(found)

    def reviewers(self) -> list[str]:
        return sorted({row["reviewer"] for row in self._rows.values()})

    def count(self) -> int:
        return len(self._rows)
