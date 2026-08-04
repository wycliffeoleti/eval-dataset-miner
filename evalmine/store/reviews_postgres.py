"""PostgreSQL review repository."""

from __future__ import annotations

import json
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from evalmine.curation.models import Review
from evalmine.store.reviews import review_from_row, review_to_row

_COLUMNS = (
    "review_id, case_id, reviewer, action, reviewed_at, note, label_before, label_after"
)
_JSON_COLUMNS = {"label_before", "label_after"}


class PostgresReviewRepository:
    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self._dsn, autocommit=True)

    def record(self, review: Review) -> bool:
        row = review_to_row(review)
        columns = _COLUMNS.split(", ")
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"INSERT INTO reviews ({_COLUMNS}) "
                f"VALUES ({', '.join(['%s'] * len(columns))}) "
                "ON CONFLICT (review_id) DO NOTHING",
                tuple(_bind(column, row[column]) for column in columns),
            )
            return cursor.rowcount == 1

    def reviews(
        self, *, case_id: str | None = None, reviewer: str | None = None
    ) -> list[Review]:
        clauses: list[str] = []
        params: list[Any] = []
        for column, value in (("case_id", case_id), ("reviewer", reviewer)):
            if value is not None:
                clauses.append(f"{column} = %s")
                params.append(value)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"SELECT {_COLUMNS} FROM reviews{where} ORDER BY reviewed_at, review_id",
                tuple(params),
            )
            rows = cursor.fetchall()
        return [review_from_row(_as_dict(row)) for row in rows]

    def reviewers(self) -> list[str]:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute("SELECT DISTINCT reviewer FROM reviews ORDER BY reviewer")
            return [name for (name,) in cursor.fetchall()]

    def count(self) -> int:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute("SELECT count(*) FROM reviews")
            return int(cursor.fetchone()[0])


def _bind(column: str, value: Any) -> Any:
    return Jsonb(value) if column in _JSON_COLUMNS and value is not None else value


def _as_dict(row: tuple[Any, ...]) -> dict[str, Any]:
    record: dict[str, Any] = dict(zip(_COLUMNS.split(", "), row))
    for column in _JSON_COLUMNS:
        if isinstance(record[column], str):
            record[column] = json.loads(record[column])
    return record
