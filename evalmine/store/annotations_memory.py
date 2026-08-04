"""In-memory annotation repository.

Holds serialised rows rather than objects, for the same reason the log store
does: the contract suite then exercises the same encode/decode path PostgreSQL
uses, and a serialisation bug fails with no database running.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Iterable

from evalmine.classify.models import Annotation, ClassificationRun, Cluster, Difficulty
from evalmine.judge.base import cache_key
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
from evalmine.classify.models import QualityVerdict


class MemoryAnnotationRepository:
    def __init__(self) -> None:
        self._runs: dict[str, dict[str, Any]] = {}
        self._clusters: dict[str, dict[int, dict[str, Any]]] = {}
        self._annotations: dict[tuple[str, str], dict[str, Any]] = {}
        self._judgements: dict[str, dict[str, Any]] = {}

    def start_run(self, run: ClassificationRun) -> None:
        self._runs[run.run_id] = run_to_row(run)

    def get_run(self, run_id: str) -> ClassificationRun | None:
        row = self._runs.get(run_id)
        return run_from_row(dict(row)) if row else None

    def latest_run(self) -> ClassificationRun | None:
        if not self._runs:
            return None
        # Ties broken by run_id so two runs created in the same millisecond
        # cannot return different answers on different calls.
        newest = max(self._runs.values(), key=lambda row: (row["created_at"], row["run_id"]))
        return run_from_row(dict(newest))

    def save_clusters(self, run_id: str, clusters: Iterable[Cluster]) -> None:
        self._require_run(run_id)
        stored = self._clusters.setdefault(run_id, {})
        for cluster in clusters:
            stored[cluster.cluster_id] = cluster_to_row(run_id, cluster)

    def clusters(self, run_id: str) -> list[Cluster]:
        rows = self._clusters.get(run_id, {})
        return [cluster_from_row(rows[key]) for key in sorted(rows)]

    def save_annotations(self, annotations: Iterable[Annotation]) -> int:
        batch = list(annotations)
        for annotation in batch:
            self._require_run(annotation.run_id)
        for annotation in batch:
            self._annotations[(annotation.run_id, annotation.log_id)] = annotation_to_row(
                annotation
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
        rows = [
            row
            for (stored_run, _), row in self._annotations.items()
            if stored_run == run_id
            and (cluster_id is None or row["cluster_id"] == cluster_id)
            and (difficulty is None or row["difficulty"] == difficulty.value)
        ]
        found = [annotation_from_row(row) for row in rows]
        if edge_cases_only:
            found = [annotation for annotation in found if annotation.is_edge_case]
        found.sort(key=lambda annotation: annotation.log_id)
        return found

    def summarise(self, run_id: str) -> RunSummary:
        return summarise(self._require_run(run_id), self.annotations(run_id))

    def cached_verdict(
        self, log_id: str, judge_id: str, prompt_version: str
    ) -> QualityVerdict | None:
        row = self._judgements.get(cache_key(log_id, judge_id, prompt_version))
        return verdict_from_json(row["verdict"]) if row else None

    def cache_verdict(self, log_id: str, verdict: QualityVerdict, *, at: datetime) -> None:
        # First write wins. The same interaction, judge and prompt should produce
        # the same verdict, so a differing second write is evidence of drift
        # rather than an update -- and keeping the original is what makes a
        # cached run reproducible.
        self._judgements.setdefault(
            cache_key(log_id, verdict.judge_id, verdict.prompt_version),
            {"verdict": verdict_to_json(verdict), "created_at": at},
        )

    def _require_run(self, run_id: str) -> ClassificationRun:
        run = self.get_run(run_id)
        if run is None:
            # Annotations reference a run by design; letting one be written
            # against a run that was never started would produce rows nothing
            # can interpret.
            raise RunNotFound(run_id)
        return run
