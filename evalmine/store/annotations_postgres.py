"""PostgreSQL annotation repository.

Runs the same contract suite as the in-memory implementation, with the same test
bodies, so the two cannot drift.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Iterable

import psycopg
from psycopg.types.json import Jsonb

from evalmine.classify.models import (
    Annotation,
    ClassificationRun,
    Cluster,
    Difficulty,
    QualityVerdict,
)
from evalmine.store.annotations import (
    RunNotFound,
    RunSummary,
    annotation_from_row,
    annotation_to_row,
    cluster_from_row,
    cluster_to_row,
    run_from_row,
    run_to_row,
    summarise,
    verdict_from_json,
    verdict_to_json,
)

_RUN_COLUMNS = (
    "run_id, created_at, embedder, judge, prompt_version, min_cluster_size, "
    "sample_size, seed, sampling_mode"
)
_CLUSTER_COLUMNS = "run_id, cluster_id, label, size, terms, representatives"
_ANNOTATION_COLUMNS = (
    "run_id, log_id, cluster_id, cluster_probability, difficulty, difficulty_source, "
    "anomalies, quality"
)
_JSON_COLUMNS = {"terms", "representatives", "anomalies", "quality", "verdict"}


class PostgresAnnotationRepository:
    def __init__(self, dsn: str) -> None:
        self._dsn = dsn

    def _connect(self) -> psycopg.Connection:
        return psycopg.connect(self._dsn, autocommit=True)

    def start_run(self, run: ClassificationRun) -> None:
        row = run_to_row(run)
        columns = _RUN_COLUMNS.split(", ")
        with self._connect() as connection:
            connection.execute(
                f"INSERT INTO classification_runs ({_RUN_COLUMNS}) "
                f"VALUES ({', '.join(['%s'] * len(columns))}) "
                "ON CONFLICT (run_id) DO NOTHING",
                tuple(row[column] for column in columns),
            )

    def get_run(self, run_id: str) -> ClassificationRun | None:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"SELECT {_RUN_COLUMNS} FROM classification_runs WHERE run_id = %s", (run_id,)
            )
            row = cursor.fetchone()
        return run_from_row(_as_dict(row, _RUN_COLUMNS)) if row else None

    def latest_run(self) -> ClassificationRun | None:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"SELECT {_RUN_COLUMNS} FROM classification_runs "
                "ORDER BY created_at DESC, run_id DESC LIMIT 1"
            )
            row = cursor.fetchone()
        return run_from_row(_as_dict(row, _RUN_COLUMNS)) if row else None

    def save_clusters(self, run_id: str, clusters: Iterable[Cluster]) -> None:
        self._require_run(run_id)
        columns = _CLUSTER_COLUMNS.split(", ")
        with self._connect() as connection, connection.cursor() as cursor:
            for cluster in clusters:
                row = cluster_to_row(run_id, cluster)
                cursor.execute(
                    f"INSERT INTO clusters ({_CLUSTER_COLUMNS}) "
                    f"VALUES ({', '.join(['%s'] * len(columns))}) "
                    "ON CONFLICT (run_id, cluster_id) DO UPDATE SET "
                    "label = EXCLUDED.label, size = EXCLUDED.size, "
                    "terms = EXCLUDED.terms, representatives = EXCLUDED.representatives",
                    tuple(_bind(column, row[column]) for column in columns),
                )

    def clusters(self, run_id: str) -> list[Cluster]:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"SELECT {_CLUSTER_COLUMNS} FROM clusters WHERE run_id = %s ORDER BY cluster_id",
                (run_id,),
            )
            rows = cursor.fetchall()
        return [cluster_from_row(_as_dict(row, _CLUSTER_COLUMNS)) for row in rows]

    def save_annotations(self, annotations: Iterable[Annotation]) -> int:
        batch = list(annotations)
        if not batch:
            return 0
        for annotation in batch:
            self._require_run(annotation.run_id)
        columns = _ANNOTATION_COLUMNS.split(", ")
        with self._connect() as connection, connection.cursor() as cursor:
            for annotation in batch:
                row = annotation_to_row(annotation)
                cursor.execute(
                    f"INSERT INTO annotations ({_ANNOTATION_COLUMNS}) "
                    f"VALUES ({', '.join(['%s'] * len(columns))}) "
                    # Re-annotating within a run replaces: a run is one pass over
                    # the sample, so a second write for the same log is a
                    # correction, not a second opinion.
                    "ON CONFLICT (run_id, log_id) DO UPDATE SET "
                    "cluster_id = EXCLUDED.cluster_id, "
                    "cluster_probability = EXCLUDED.cluster_probability, "
                    "difficulty = EXCLUDED.difficulty, "
                    "difficulty_source = EXCLUDED.difficulty_source, "
                    "anomalies = EXCLUDED.anomalies, quality = EXCLUDED.quality",
                    tuple(_bind(column, row[column]) for column in columns),
                )
        return len(batch)

    def annotations(
        self,
        run_id: str,
        *,
        cluster_id: int | None = None,
        difficulty: Difficulty | None = None,
        edge_cases_only: bool = False,
    ) -> list[Annotation]:
        clauses = ["run_id = %s"]
        params: list[Any] = [run_id]
        if cluster_id is not None:
            clauses.append("cluster_id = %s")
            params.append(cluster_id)
        if difficulty is not None:
            clauses.append("difficulty = %s")
            params.append(difficulty.value)
        if edge_cases_only:
            clauses.append("(jsonb_array_length(anomalies) > 0 OR difficulty = 'adversarial')")

        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                f"SELECT {_ANNOTATION_COLUMNS} FROM annotations "
                f"WHERE {' AND '.join(clauses)} ORDER BY log_id",
                tuple(params),
            )
            rows = cursor.fetchall()
        return [annotation_from_row(_as_dict(row, _ANNOTATION_COLUMNS)) for row in rows]

    def summarise(self, run_id: str) -> RunSummary:
        return summarise(self._require_run(run_id), self.annotations(run_id))

    def cached_verdict(
        self, log_id: str, judge_id: str, prompt_version: str
    ) -> QualityVerdict | None:
        with self._connect() as connection, connection.cursor() as cursor:
            cursor.execute(
                "SELECT verdict FROM judgements "
                "WHERE log_id = %s AND judge_id = %s AND prompt_version = %s",
                (log_id, judge_id, prompt_version),
            )
            row = cursor.fetchone()
        if not row:
            return None
        payload = row[0]
        return verdict_from_json(json.loads(payload) if isinstance(payload, str) else payload)

    def cache_verdict(self, log_id: str, verdict: QualityVerdict, *, at: datetime) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO judgements (log_id, judge_id, prompt_version, verdict, created_at) "
                "VALUES (%s, %s, %s, %s, %s) "
                "ON CONFLICT (log_id, judge_id, prompt_version) DO NOTHING",
                (
                    log_id,
                    verdict.judge_id,
                    verdict.prompt_version,
                    Jsonb(verdict_to_json(verdict)),
                    at,
                ),
            )

    def _require_run(self, run_id: str) -> ClassificationRun:
        run = self.get_run(run_id)
        if run is None:
            raise RunNotFound(run_id)
        return run


def _bind(column: str, value: Any) -> Any:
    return Jsonb(value) if column in _JSON_COLUMNS and value is not None else value


def _as_dict(row: tuple[Any, ...], columns: str) -> dict[str, Any]:
    record: dict[str, Any] = dict(zip(columns.split(", "), row))
    for column in _JSON_COLUMNS & record.keys():
        if isinstance(record[column], str):
            record[column] = json.loads(record[column])
    return record
