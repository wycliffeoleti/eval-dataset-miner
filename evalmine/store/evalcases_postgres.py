"""PostgreSQL eval case repository.

Runs the same contract suite as the in-memory implementation.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import numpy as np
import psycopg
from psycopg.types.json import Jsonb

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

_CASE_COLUMNS = (
    "case_id, log_id, source_run_id, created_at, prompt, system_prompt, cluster_id, "
    "cluster_label, difficulty, anomalies, expected_quality, expected_behaviour, "
    "behaviour_provenance, must_contain, must_not_contain, golden, confidence, status, "
    "embedding, embedder"
)
_REVIEW_COLUMNS = (
    "case_id, log_id, queued_at, reason, confidence, run_scores, similar_case_ids, resolved"
)
_JSON_COLUMNS = {
    "anomalies", "must_contain", "must_not_contain", "golden", "confidence",
    "run_scores", "similar_case_ids",
}


class PostgresEvalCaseRepository:
    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self._dsn, autocommit=True)

    def add(self, case: EvalCase, *, embedding: np.ndarray | None, embedder: str) -> bool:
        row = case_to_row(case, embedding=embedding, embedder=embedder)
        columns = _CASE_COLUMNS.split(", ")
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"INSERT INTO eval_cases ({_CASE_COLUMNS}) "
                f"VALUES ({', '.join(['%s'] * len(columns))}) "
                "ON CONFLICT (case_id) DO NOTHING",
                tuple(_bind(column, row[column]) for column in columns),
            )
            return cursor.rowcount == 1

    def update(self, case: EvalCase) -> bool:
        # Embedding and embedder are left alone: curation changes labels and
        # status, never what the case is about.
        row = case_to_row(case, embedding=None, embedder="")
        mutable = [
            column for column in _CASE_COLUMNS.split(", ")
            if column not in {"case_id", "embedding", "embedder"}
        ]
        assignments = ", ".join(f"{column} = %s" for column in mutable)
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"UPDATE eval_cases SET {assignments} WHERE case_id = %s",
                tuple(_bind(column, row[column]) for column in mutable) + (case.case_id,),
            )
            return cursor.rowcount == 1

    def get(self, case_id: str) -> EvalCase | None:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"SELECT {_CASE_COLUMNS} FROM eval_cases WHERE case_id = %s", (case_id,)
            )
            row = cursor.fetchone()
        return case_from_row(_as_dict(row, _CASE_COLUMNS)) if row else None

    def count(self) -> int:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute("SELECT count(*) FROM eval_cases")
            return int(cursor.fetchone()[0])

    def cases(
        self,
        *,
        status: CaseStatus | None = None,
        difficulty: Difficulty | None = None,
        cluster_id: int | None = None,
        limit: int | None = None,
    ) -> list[EvalCase]:
        clauses: list[str] = []
        params: list[Any] = []
        for column, value in (
            ("status", status.value if status else None),
            ("difficulty", difficulty.value if difficulty else None),
            ("cluster_id", cluster_id),
        ):
            if value is not None:
                clauses.append(f"{column} = %s")
                params.append(value)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        statement = (
            f"SELECT {_CASE_COLUMNS} FROM eval_cases{where} ORDER BY created_at, case_id"
        )
        if limit is not None:
            statement += " LIMIT %s"
            params.append(limit)
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(statement, tuple(params))
            rows = cursor.fetchall()
        return [case_from_row(_as_dict(row, _CASE_COLUMNS)) for row in rows]

    def embeddings(self, embedder: str) -> list[tuple[str, np.ndarray]]:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                "SELECT case_id, embedding FROM eval_cases "
                "WHERE embedder = %s AND embedding IS NOT NULL",
                (embedder,),
            )
            rows = cursor.fetchall()
        return [(case_id, np.asarray(vector, dtype=np.float64)) for case_id, vector in rows]

    def cases_per_cluster(self) -> dict[int, int]:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute("SELECT cluster_id, count(*) FROM eval_cases GROUP BY cluster_id")
            return {int(cluster_id): int(count) for cluster_id, count in cursor.fetchall()}

    def stats(self) -> DatasetStats:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(f"SELECT {_CASE_COLUMNS} FROM eval_cases")
            rows = [_as_dict(row, _CASE_COLUMNS) for row in cursor.fetchall()]
        return summarise(rows)

    def enqueue_review(self, item: ReviewItem, *, at: datetime) -> bool:
        row = review_to_row(item, at=at)
        columns = _REVIEW_COLUMNS.split(", ")
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"INSERT INTO review_queue ({_REVIEW_COLUMNS}) "
                f"VALUES ({', '.join(['%s'] * len(columns))}) "
                "ON CONFLICT (case_id) DO NOTHING",
                tuple(_bind(column, row[column]) for column in columns),
            )
            return cursor.rowcount == 1

    def review_queue(self, *, include_resolved: bool = False) -> list[ReviewItem]:
        where = "" if include_resolved else " WHERE NOT resolved"
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"SELECT {_REVIEW_COLUMNS} FROM review_queue{where} ORDER BY queued_at, case_id"
            )
            rows = cursor.fetchall()
        return [review_from_row(_as_dict(row, _REVIEW_COLUMNS)) for row in rows]

    def resolve_review(self, case_id: str) -> bool:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                "UPDATE review_queue SET resolved = TRUE "
                "WHERE case_id = %s AND NOT resolved",
                (case_id,),
            )
            return cursor.rowcount == 1


def _bind(column: str, value: Any) -> Any:
    return Jsonb(value) if column in _JSON_COLUMNS and value is not None else value


def _as_dict(row: tuple[Any, ...], columns: str) -> dict[str, Any]:
    record: dict[str, Any] = dict(zip(columns.split(", "), row))
    for column in _JSON_COLUMNS & record.keys():
        if isinstance(record[column], str):
            record[column] = json.loads(record[column])
    return record
