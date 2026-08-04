"""In-memory log repository.

Holds serialised rows rather than objects, so the shared contract suite
exercises the same encode/decode path the PostgreSQL store uses. A serialisation
bug therefore fails with no database running.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Iterable

from evalmine.core.models import CallStatus, InteractionLog
from evalmine.store.base import (
    AddResult,
    CorpusStats,
    StoredLog,
    ensure_storable,
    from_row,
    rank,
    to_row,
)


class MemoryLogRepository:
    def __init__(self) -> None:
        self._rows: dict[str, dict[str, Any]] = {}

    def add(self, log: InteractionLog, *, first_seen_at: datetime) -> bool:
        ensure_storable(log)
        if log.log_id in self._rows:
            # First write wins. Re-ingesting a source must not move
            # first_seen_at, or corpus freshness would reset every night.
            return False
        self._rows[log.log_id] = to_row(log, first_seen_at=first_seen_at)
        return True

    def add_many(self, logs: Iterable[InteractionLog], *, first_seen_at: datetime) -> AddResult:
        # Every record is checked before any is written. A partially applied
        # batch leaves the caller unable to say which records landed, which makes
        # a retry unsafe.
        batch = list(logs)
        for log in batch:
            ensure_storable(log)
        stored = duplicates = 0
        for log in batch:
            if self.add(log, first_seen_at=first_seen_at):
                stored += 1
            else:
                duplicates += 1
        return AddResult(stored=stored, duplicates=duplicates)

    def get(self, log_id: str) -> StoredLog | None:
        row = self._rows.get(log_id)
        return from_row(row) if row else None

    def count(self) -> int:
        return len(self._rows)

    def query(
        self,
        *,
        feature: str | None = None,
        model: str | None = None,
        status: CallStatus | None = None,
        synthetic: bool | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int | None = None,
    ) -> list[StoredLog]:
        selected = [
            row
            for row in self._rows.values()
            if (feature is None or row["feature"] == feature)
            and (model is None or row["model"] == model)
            and (status is None or row["status"] == status.value)
            and (synthetic is None or row["synthetic"] is synthetic)
            and (since is None or row["occurred_at"] >= since)
            and (until is None or row["occurred_at"] < until)
        ]
        selected.sort(key=lambda row: (row["occurred_at"], row["log_id"]))
        if limit is not None:
            selected = selected[:limit]
        return [from_row(row) for row in selected]

    def stats(self) -> CorpusStats:
        rows = list(self._rows.values())
        if not rows:
            return CorpusStats(0, 0, 0, None, None, (), (), ())
        by_feature: dict[str, int] = {}
        by_model: dict[str, int] = {}
        by_status: dict[str, int] = {}
        for row in rows:
            by_feature[row["feature"]] = by_feature.get(row["feature"], 0) + 1
            by_model[row["model"]] = by_model.get(row["model"], 0) + 1
            by_status[row["status"]] = by_status.get(row["status"], 0) + 1
        timestamps = [row["occurred_at"] for row in rows]
        return CorpusStats(
            total=len(rows),
            synthetic=sum(1 for row in rows if row["synthetic"]),
            redaction_hits=sum(
                hit["count"] for row in rows for hit in row["redaction"]["hits"]
            ),
            earliest=min(timestamps),
            latest=max(timestamps),
            by_feature=rank(by_feature),
            by_model=rank(by_model),
            by_status=rank(by_status),
        )
