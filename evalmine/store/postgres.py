"""PostgreSQL log repository.

Runs the same contract suite as the in-memory store, with the same test bodies,
so the two cannot drift. Aggregation happens in SQL rather than in Python: a
production log warehouse does not fit in a process, and ``stats()`` over it has
to be a query.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import psycopg
from psycopg.types.json import Jsonb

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

MIGRATIONS = Path(__file__).resolve().parents[2] / "migrations"

_COLUMNS = (
    "log_id, occurred_at, first_seen_at, feature, model, provider, environment, "
    "session_id, source, synthetic, status, finish_reason, latency_ms, "
    "prompt_tokens, completion_tokens, system_prompt, user_prompt, response_text, "
    "params, feedback, redaction"
)
_JSON_COLUMNS = ("params", "feedback", "redaction")


def apply_migrations(dsn: str) -> None:
    files = sorted(MIGRATIONS.glob("*.sql"))
    if not files:
        raise FileNotFoundError(f"no migrations found under {MIGRATIONS}")
    with psycopg.connect(dsn, autocommit=True) as connection:
        for path in files:
            connection.execute(path.read_text(encoding="utf-8"))


class PostgresLogRepository:
    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self._dsn, autocommit=True)

    def add(self, log: InteractionLog, *, first_seen_at: datetime) -> bool:
        return self.add_many([log], first_seen_at=first_seen_at).stored == 1

    def add_many(self, logs: Iterable[InteractionLog], *, first_seen_at: datetime) -> AddResult:
        rows = []
        for log in logs:
            ensure_storable(log)
            rows.append(to_row(log, first_seen_at=first_seen_at))
        if not rows:
            return AddResult(stored=0, duplicates=0)

        placeholders = ", ".join(["%s"] * len(_COLUMNS.split(", ")))
        statement = (
            f"INSERT INTO interaction_logs ({_COLUMNS}) VALUES ({placeholders}) "
            # First write wins, and re-ingesting a source is therefore free.
            # Without this, a nightly run over unchanged files would either
            # duplicate the corpus or move every first_seen_at forward.
            "ON CONFLICT (log_id) DO NOTHING"
        )
        stored = 0
        with self._connect() as connection, connection.cursor() as cursor:
            for row in rows:
                cursor.execute(statement, _values(row))
                stored += cursor.rowcount
        return AddResult(stored=stored, duplicates=len(rows) - stored)

    def get(self, log_id: str) -> StoredLog | None:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"SELECT {_COLUMNS} FROM interaction_logs WHERE log_id = %s", (log_id,)
            )
            row = cursor.fetchone()
        return from_row(_as_dict(row)) if row else None

    def count(self) -> int:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute("SELECT count(*) FROM interaction_logs")
            return int(cursor.fetchone()[0])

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
        clauses: list[str] = []
        params: list[Any] = []
        for column, value in (
            ("feature", feature),
            ("model", model),
            ("status", status.value if status else None),
            ("synthetic", synthetic),
        ):
            if value is not None:
                clauses.append(f"{column} = %s")
                params.append(value)
        if since is not None:
            clauses.append("occurred_at >= %s")
            params.append(since)
        if until is not None:
            clauses.append("occurred_at < %s")
            params.append(until)

        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        # Tie-broken by log_id so two stores cannot disagree on ordering, which
        # would make the seeded samplers non-reproducible across backends.
        statement = (
            f"SELECT {_COLUMNS} FROM interaction_logs{where} ORDER BY occurred_at, log_id"
        )
        if limit is not None:
            statement += " LIMIT %s"
            params.append(limit)

        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(statement, tuple(params))
            rows = cursor.fetchall()
        return [from_row(_as_dict(row)) for row in rows]

    def stats(self) -> CorpusStats:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT count(*),
                       count(*) FILTER (WHERE synthetic),
                       coalesce(sum(hits.total), 0),
                       min(occurred_at),
                       max(occurred_at)
                FROM interaction_logs
                LEFT JOIN LATERAL (
                    SELECT sum((hit->>'count')::int) AS total
                    FROM jsonb_array_elements(redaction->'hits') AS hit
                ) AS hits ON TRUE
                """
            )
            total, synthetic, redaction_hits, earliest, latest = cursor.fetchone()
            if not total:
                return CorpusStats(0, 0, 0, None, None, (), (), ())

            grouped: dict[str, dict[str, int]] = {}
            for column in ("feature", "model", "status"):
                cursor.execute(
                    f"SELECT {column}, count(*) FROM interaction_logs GROUP BY {column}"
                )
                grouped[column] = {name: int(count) for name, count in cursor.fetchall()}

        return CorpusStats(
            total=int(total),
            synthetic=int(synthetic),
            redaction_hits=int(redaction_hits),
            earliest=earliest,
            latest=latest,
            by_feature=rank(grouped["feature"]),
            by_model=rank(grouped["model"]),
            by_status=rank(grouped["status"]),
        )


def _values(row: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(
        Jsonb(row[column]) if column in _JSON_COLUMNS else row[column]
        for column in _COLUMNS.split(", ")
    )


def _as_dict(row: tuple[Any, ...]) -> dict[str, Any]:
    record: dict[str, Any] = dict(zip(_COLUMNS.split(", "), row))
    for column in _JSON_COLUMNS:
        if isinstance(record[column], str):
            record[column] = json.loads(record[column])
    return record
