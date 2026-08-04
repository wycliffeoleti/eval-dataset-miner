"""The annotation repository contract, and the serialisation both stores share.

Same shape as the log repository: a protocol, an in-memory implementation that
round-trips through the shared serialisation helpers, and a PostgreSQL one, both
run against one contract suite so they cannot drift.

The judgement cache is deliberately *not* scoped to a run. A verdict is a
function of the interaction, the judge, and the prompt — none of which a run
changes — so re-classifying the same corpus should cost no inference at all.
That is the difference between a pipeline you iterate on and one you run once.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Protocol, Sequence

from evalmine.classify.models import (
    Annotation,
    AnomalyKind,
    ClassificationRun,
    Cluster,
    Difficulty,
    DifficultySource,
    QualityVerdict,
)
from evalmine.core.models import require_aware_utc


class AnnotationRepositoryError(Exception):
    """Base class for annotation store failures."""


class RunNotFound(AnnotationRepositoryError):
    def __init__(self, run_id: str) -> None:
        super().__init__(f"no classification run named {run_id!r}")
        self.run_id = run_id


@dataclass(frozen=True, slots=True)
class RunSummary:
    run: ClassificationRun
    annotated: int
    edge_cases: int
    judged: int
    by_difficulty: tuple[tuple[str, int], ...]
    by_polarity: tuple[tuple[str, int], ...]
    by_anomaly: tuple[tuple[str, int], ...]


class AnnotationRepository(Protocol):
    def start_run(self, run: ClassificationRun) -> None:
        ...

    def get_run(self, run_id: str) -> ClassificationRun | None:
        ...

    def latest_run(self) -> ClassificationRun | None:
        ...

    def save_clusters(self, run_id: str, clusters: Iterable[Cluster]) -> None:
        ...

    def clusters(self, run_id: str) -> list[Cluster]:
        ...

    def save_annotations(self, annotations: Iterable[Annotation]) -> int:
        ...

    def annotations(
        self,
        run_id: str,
        *,
        cluster_id: int | None = None,
        difficulty: Difficulty | None = None,
        edge_cases_only: bool = False,
    ) -> list[Annotation]:
        ...

    def summarise(self, run_id: str) -> RunSummary:
        ...

    def cached_verdict(
        self, log_id: str, judge_id: str, prompt_version: str
    ) -> QualityVerdict | None:
        ...

    def cache_verdict(self, log_id: str, verdict: QualityVerdict, *, at: datetime) -> None:
        ...


def verdict_to_json(verdict: QualityVerdict) -> dict[str, Any]:
    return {
        "score": verdict.score,
        "helpful": verdict.helpful,
        "accurate": verdict.accurate,
        "complete": verdict.complete,
        "rationale": verdict.rationale,
        "judge_id": verdict.judge_id,
        "prompt_version": verdict.prompt_version,
    }


def verdict_from_json(payload: dict[str, Any] | None) -> QualityVerdict | None:
    if not payload:
        return None
    return QualityVerdict(
        score=payload["score"],
        helpful=payload["helpful"],
        accurate=payload["accurate"],
        complete=payload["complete"],
        rationale=payload["rationale"],
        judge_id=payload["judge_id"],
        prompt_version=payload["prompt_version"],
    )


def annotation_to_row(annotation: Annotation) -> dict[str, Any]:
    return {
        "run_id": annotation.run_id,
        "log_id": annotation.log_id,
        "cluster_id": annotation.cluster_id,
        "cluster_probability": annotation.cluster_probability,
        "difficulty": annotation.difficulty.value,
        "difficulty_source": annotation.difficulty_source.value,
        "anomalies": [kind.value for kind in annotation.anomalies],
        "quality": verdict_to_json(annotation.quality) if annotation.quality else None,
    }


def annotation_from_row(row: dict[str, Any]) -> Annotation:
    return Annotation(
        run_id=row["run_id"],
        log_id=row["log_id"],
        cluster_id=row["cluster_id"],
        cluster_probability=row["cluster_probability"],
        difficulty=Difficulty(row["difficulty"]),
        difficulty_source=DifficultySource(row["difficulty_source"]),
        anomalies=tuple(AnomalyKind(kind) for kind in row["anomalies"] or ()),
        quality=verdict_from_json(row["quality"]),
    )


def run_to_row(run: ClassificationRun) -> dict[str, Any]:
    return {
        "run_id": run.run_id,
        "created_at": require_aware_utc(run.created_at, "created_at"),
        "embedder": run.embedder,
        "judge": run.judge,
        "prompt_version": run.prompt_version,
        "min_cluster_size": run.min_cluster_size,
        "sample_size": run.sample_size,
        "seed": run.seed,
        "sampling_mode": run.sampling_mode,
    }


def run_from_row(row: dict[str, Any]) -> ClassificationRun:
    return ClassificationRun(**row)


def cluster_to_row(run_id: str, cluster: Cluster) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "cluster_id": cluster.cluster_id,
        "label": cluster.label,
        "size": cluster.size,
        "terms": list(cluster.terms),
        "representatives": list(cluster.representatives),
    }


def cluster_from_row(row: dict[str, Any]) -> Cluster:
    return Cluster(
        cluster_id=row["cluster_id"],
        label=row["label"],
        size=row["size"],
        terms=tuple(row["terms"] or ()),
        representatives=tuple(row["representatives"] or ()),
    )


def summarise(run: ClassificationRun, annotations: Sequence[Annotation]) -> RunSummary:
    """Aggregate annotations into a run summary.

    Shared by both stores rather than reimplemented in SQL. The counts are over a
    single run's annotations — thousands at most — so pulling them is cheap, and
    one implementation cannot disagree with itself.
    """
    by_difficulty: dict[str, int] = {}
    by_polarity: dict[str, int] = {}
    by_anomaly: dict[str, int] = {}
    for annotation in annotations:
        by_difficulty[annotation.difficulty.value] = (
            by_difficulty.get(annotation.difficulty.value, 0) + 1
        )
        by_polarity[annotation.polarity.value] = by_polarity.get(annotation.polarity.value, 0) + 1
        for kind in annotation.anomalies:
            by_anomaly[kind.value] = by_anomaly.get(kind.value, 0) + 1

    def rank(counts: dict[str, int]) -> tuple[tuple[str, int], ...]:
        return tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    return RunSummary(
        run=run,
        annotated=len(annotations),
        edge_cases=sum(1 for annotation in annotations if annotation.is_edge_case),
        judged=sum(1 for annotation in annotations if annotation.quality is not None),
        by_difficulty=rank(by_difficulty),
        by_polarity=rank(by_polarity),
        by_anomaly=rank(by_anomaly),
    )
