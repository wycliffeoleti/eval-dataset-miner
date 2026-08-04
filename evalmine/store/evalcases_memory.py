"""In-memory eval case repository.

Serialised rows, not objects, so the contract suite exercises the same
encode/decode path PostgreSQL uses.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np

from evalmine.classify.models import Difficulty
from evalmine.labeling.models import CaseStatus, EvalCase, ReviewItem
from evalmine.store.evalcases import (
    DatasetStats,
    case_from_row,
    case_to_row,
    review_from_row,
    review_to_row,
    summarise,
)


def _vector(row: dict[str, Any]):
    return np.asarray(row["embedding"], dtype=np.float64) if row["embedding"] else None


class MemoryEvalCaseRepository:
    def __init__(self) -> None:
        self._cases: dict[str, dict[str, Any]] = {}
        self._reviews: dict[str, dict[str, Any]] = {}

    def add(self, case: EvalCase, *, embedding: np.ndarray | None, embedder: str) -> bool:
        if case.case_id in self._cases:
            # First write wins, as everywhere else in this project: re-running
            # the pipeline over an unchanged corpus must add nothing.
            return False
        self._cases[case.case_id] = case_to_row(case, embedding=embedding, embedder=embedder)
        return True

    def update(self, case: EvalCase) -> bool:
        existing = self._cases.get(case.case_id)
        if existing is None:
            return False
        # The embedding and its embedder are preserved: curation changes labels
        # and status, never what the case is about, so re-embedding would be
        # wasted work and would silently re-key duplicate detection.
        self._cases[case.case_id] = case_to_row(
            case, embedding=_vector(existing), embedder=existing["embedder"]
        )
        return True

    def get(self, case_id: str) -> EvalCase | None:
        row = self._cases.get(case_id)
        return case_from_row(row) if row else None

    def count(self) -> int:
        return len(self._cases)

    def cases(
        self,
        *,
        status: CaseStatus | None = None,
        difficulty: Difficulty | None = None,
        cluster_id: int | None = None,
        limit: int | None = None,
    ) -> list[EvalCase]:
        selected = [
            row
            for row in self._cases.values()
            if (status is None or row["status"] == status.value)
            and (difficulty is None or row["difficulty"] == difficulty.value)
            and (cluster_id is None or row["cluster_id"] == cluster_id)
        ]
        selected.sort(key=lambda row: (row["created_at"], row["case_id"]))
        if limit is not None:
            selected = selected[:limit]
        return [case_from_row(row) for row in selected]

    def embeddings(self, embedder: str) -> list[tuple[str, np.ndarray]]:
        return [
            (row["case_id"], np.asarray(row["embedding"], dtype=np.float64))
            for row in self._cases.values()
            if row["embedding"] and row["embedder"] == embedder
        ]

    def cases_per_cluster(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for row in self._cases.values():
            counts[row["cluster_id"]] = counts.get(row["cluster_id"], 0) + 1
        return counts

    def stats(self) -> DatasetStats:
        return summarise(list(self._cases.values()))

    def enqueue_review(self, item: ReviewItem, *, at: datetime) -> bool:
        if item.case_id in self._reviews:
            return False
        self._reviews[item.case_id] = review_to_row(item, at=at)
        return True

    def review_queue(self, *, include_resolved: bool = False) -> list[ReviewItem]:
        rows = [
            row
            for row in self._reviews.values()
            if include_resolved or not row["resolved"]
        ]
        rows.sort(key=lambda row: (row["queued_at"], row["case_id"]))
        return [review_from_row(row) for row in rows]

    def resolve_review(self, case_id: str) -> bool:
        row = self._reviews.get(case_id)
        if row is None or row["resolved"]:
            return False
        row["resolved"] = True
        return True
