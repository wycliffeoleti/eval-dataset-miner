"""PostgreSQL eval run repository.

Runs the same contract suite as the in-memory implementation.
"""

from __future__ import annotations

import json
from typing import Any, Sequence

import psycopg
from psycopg.types.json import Jsonb

from evalmine.evaluate.models import EvalResult, EvalRun, Verdict
from evalmine.store.evalruns import (
    EvalRunNotFound,
    result_from_row,
    result_to_row,
    run_from_row,
    run_to_row,
)

_RUN_COLUMNS = "run_id, created_at, target, judge, dataset_size, scorer_version"
_RESULT_COLUMNS = (
    "run_id, case_id, verdict, response, latency_ms, dimensions, failure_detail, "
    "difficulty, cluster_id"
)
_JSON_COLUMNS = {"dimensions"}


class PostgresEvalRunRepository:
    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self._dsn, autocommit=True)

    def start_run(self, run: EvalRun) -> None:
        row = run_to_row(run)
        columns = _RUN_COLUMNS.split(", ")
        with self._connect() as connection:
            connection.execute(
                f"INSERT INTO eval_runs ({_RUN_COLUMNS}) "
                f"VALUES ({', '.join(['%s'] * len(columns))}) "
                "ON CONFLICT (run_id) DO NOTHING",
                tuple(row[column] for column in columns),
            )

    def get_run(self, run_id: str) -> EvalRun | None:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"SELECT {_RUN_COLUMNS} FROM eval_runs WHERE run_id = %s", (run_id,)
            )
            row = cursor.fetchone()
        return run_from_row(_as_dict(row, _RUN_COLUMNS)) if row else None

    def latest_run(self, *, target: str | None = None) -> EvalRun | None:
        where = " WHERE target = %s" if target else ""
        params = (target,) if target else ()
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"SELECT {_RUN_COLUMNS} FROM eval_runs{where} "
                "ORDER BY created_at DESC, run_id DESC LIMIT 1",
                params,
            )
            row = cursor.fetchone()
        return run_from_row(_as_dict(row, _RUN_COLUMNS)) if row else None

    def previous_run(self, run_id: str) -> EvalRun | None:
        current = self.get_run(run_id)
        if current is None:
            raise EvalRunNotFound(run_id)
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"SELECT {_RUN_COLUMNS} FROM eval_runs "
                "WHERE target = %s AND (created_at, run_id) < (%s, %s) "
                "ORDER BY created_at DESC, run_id DESC LIMIT 1",
                (current.target, current.created_at, current.run_id),
            )
            row = cursor.fetchone()
        return run_from_row(_as_dict(row, _RUN_COLUMNS)) if row else None

    def save_results(self, results: Sequence[EvalResult]) -> int:
        if not results:
            return 0
        for result in results:
            if self.get_run(result.run_id) is None:
                raise EvalRunNotFound(result.run_id)
        columns = _RESULT_COLUMNS.split(", ")
        with self._connect() as connection, connection.cursor() as cursor:
            for result in results:
                row = result_to_row(result)
                cursor.execute(
                    f"INSERT INTO eval_results ({_RESULT_COLUMNS}) "
                    f"VALUES ({', '.join(['%s'] * len(columns))}) "
                    "ON CONFLICT (run_id, case_id) DO UPDATE SET "
                    "verdict = EXCLUDED.verdict, response = EXCLUDED.response, "
                    "latency_ms = EXCLUDED.latency_ms, dimensions = EXCLUDED.dimensions, "
                    "failure_detail = EXCLUDED.failure_detail",
                    tuple(_bind(column, row[column]) for column in columns),
                )
        return len(results)

    def results(self, run_id: str, *, verdict: Verdict | None = None) -> list[EvalResult]:
        clauses = ["run_id = %s"]
        params: list[Any] = [run_id]
        if verdict is not None:
            clauses.append("verdict = %s")
            params.append(verdict.value)
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"SELECT {_RESULT_COLUMNS} FROM eval_results "
                f"WHERE {' AND '.join(clauses)} ORDER BY case_id",
                tuple(params),
            )
            rows = cursor.fetchall()
        return [result_from_row(_as_dict(row, _RESULT_COLUMNS)) for row in rows]

    def runs(self, *, limit: int | None = None) -> list[EvalRun]:
        statement = f"SELECT {_RUN_COLUMNS} FROM eval_runs ORDER BY created_at DESC, run_id DESC"
        params: tuple[Any, ...] = ()
        if limit is not None:
            statement += " LIMIT %s"
            params = (limit,)
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(statement, params)
            rows = cursor.fetchall()
        return [run_from_row(_as_dict(row, _RUN_COLUMNS)) for row in rows]


def _bind(column: str, value: Any) -> Any:
    return Jsonb(value) if column in _JSON_COLUMNS and value is not None else value


def _as_dict(row: tuple[Any, ...], columns: str) -> dict[str, Any]:
    record: dict[str, Any] = dict(zip(columns.split(", "), row))
    for column in _JSON_COLUMNS & record.keys():
        if isinstance(record[column], str):
            record[column] = json.loads(record[column])
    return record
