"""Wires the classifier together: embed, cluster, name, detect, judge, estimate.

The order is the design. Clustering has to finish before anomalies can be
detected, because `NOVEL` and `LOW_CONFIDENCE` are statements about cluster
membership. Judging comes last and is the only step that costs anything, so it is
the only step with a cache in front of it.

Nothing here raises on a bad record. A judge failure is counted and the
annotation is stored unjudged — which is a different, recoverable state from
"judged badly", and one a later run can fill in without redoing the rest.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Sequence

from evalmine.classify.anomaly import AnomalyConfig, LengthThresholds, detect
from evalmine.classify.clustering import ClusteringConfig, cluster
from evalmine.classify.difficulty import Adjudicator, DifficultyConfig, estimate
from evalmine.classify.models import (
    Annotation,
    ClassificationRun,
    Cluster,
    Difficulty,
    QualityVerdict,
)
from evalmine.classify.naming import name_clusters
from evalmine.clock import Clock, SystemClock
from evalmine.core.models import InteractionLog
from evalmine.embedding.base import Embedder
from evalmine.judge.base import Judge, JudgeFailure
from evalmine.store.annotations import AnnotationRepository


@dataclass(frozen=True, slots=True)
class ClassifyReport:
    run_id: str
    classified: int = 0
    clusters: int = 0
    noise: int = 0
    edge_cases: int = 0
    judged: int = 0
    cache_hits: int = 0
    judge_failures: int = 0
    adversarial: int = 0
    failures: tuple[JudgeFailure, ...] = field(default=())

    @property
    def inference_calls(self) -> int:
        """Judgements that actually cost a model call."""
        return self.judged - self.cache_hits

    def summary(self) -> str:
        return (
            f"classified {self.classified} | {self.clusters} clusters | "
            f"{self.noise} novel | {self.edge_cases} edge cases | "
            f"judged {self.judged} ({self.cache_hits} cached, "
            f"{self.judge_failures} failed) | {self.adversarial} adversarial"
        )


class ClassifyPipeline:
    def __init__(
        self,
        repository: AnnotationRepository,
        *,
        embedder: Embedder,
        judge: Judge,
        adjudicator: Adjudicator | None = None,
        clock: Clock | None = None,
        clustering: ClusteringConfig = ClusteringConfig(),
        anomalies: AnomalyConfig = AnomalyConfig(),
        difficulty: DifficultyConfig = DifficultyConfig(),
    ) -> None:
        self._repository = repository
        self._embedder = embedder
        self._judge = judge
        self._adjudicator = adjudicator
        self._clock = clock or SystemClock()
        self._clustering = clustering
        self._anomalies = anomalies
        self._difficulty = difficulty

    def classify(
        self,
        logs: Sequence[InteractionLog],
        *,
        seed: int = 0,
        sampling_mode: str = "signal_boosted",
        run_id: str | None = None,
    ) -> ClassifyReport:
        run = ClassificationRun(
            run_id=run_id or f"run-{uuid.uuid4().hex[:12]}",
            created_at=self._clock.now(),
            embedder=self._embedder.name,
            judge=self._judge.judge_id,
            prompt_version=self._judge.prompt_version,
            min_cluster_size=self._clustering.min_cluster_size,
            sample_size=len(logs),
            seed=seed,
            sampling_mode=sampling_mode,
        )
        self._repository.start_run(run)
        if not logs:
            return ClassifyReport(run_id=run.run_id)

        result = cluster(self._embedder.embed([log.user_prompt for log in logs]), self._clustering)
        named = name_clusters(
            [log.user_prompt for log in logs],
            result.labels,
            result.probabilities,
            log_ids=[log.log_id for log in logs],
        )
        self._repository.save_clusters(run.run_id, list(named.values()))

        thresholds = LengthThresholds.of(logs, self._anomalies)
        annotations: list[Annotation] = []
        judged = cache_hits = failures_count = 0
        failures: list[JudgeFailure] = []

        for position, log in enumerate(logs):
            cluster_id = int(result.labels[position])
            probability = float(result.probabilities[position])
            verdict, was_cached, failure = self._assess(log)
            if verdict is not None:
                judged += 1
                cache_hits += int(was_cached)
            if failure is not None:
                failures_count += 1
                if len(failures) < 10:
                    failures.append(failure)

            difficulty, source = estimate(
                log, adjudicator=self._adjudicator, config=self._difficulty
            )
            annotations.append(
                Annotation(
                    log_id=log.log_id,
                    run_id=run.run_id,
                    cluster_id=cluster_id,
                    cluster_probability=probability,
                    difficulty=difficulty,
                    difficulty_source=source,
                    anomalies=detect(
                        log,
                        cluster_id=cluster_id,
                        cluster_probability=probability,
                        thresholds=thresholds,
                        config=self._anomalies,
                    ),
                    quality=verdict,
                )
            )

        self._repository.save_annotations(annotations)
        return ClassifyReport(
            run_id=run.run_id,
            classified=len(annotations),
            clusters=result.n_clusters,
            noise=result.noise_count,
            edge_cases=sum(1 for annotation in annotations if annotation.is_edge_case),
            judged=judged,
            cache_hits=cache_hits,
            judge_failures=failures_count,
            adversarial=sum(
                1 for annotation in annotations if annotation.difficulty is Difficulty.ADVERSARIAL
            ),
            failures=tuple(failures),
        )

    def _assess(
        self, log: InteractionLog
    ) -> tuple[QualityVerdict | None, bool, JudgeFailure | None]:
        cached = self._repository.cached_verdict(
            log.log_id, self._judge.judge_id, self._judge.prompt_version
        )
        if cached is not None:
            return cached, True, None

        outcome = self._judge.assess(log)
        if isinstance(outcome, JudgeFailure):
            # Stored unjudged rather than dropped. "Not judged" is recoverable by
            # a later run without redoing the clustering; a discarded record is
            # not recoverable at all.
            return None, False, outcome
        self._repository.cache_verdict(log.log_id, outcome, at=self._clock.now())
        return outcome, False, None


def cluster_table(clusters: Sequence[Cluster], limit: int = 12) -> str:
    """The traffic distribution, largest first."""
    ordered = sorted(clusters, key=lambda item: (item.is_noise, -item.size, item.cluster_id))
    total = sum(item.size for item in ordered) or 1
    lines = []
    for item in ordered[:limit]:
        share = 100.0 * item.size / total
        lines.append(f"    {item.cluster_id:>4}  {item.size:>6}  {share:5.1f}%  {item.label}")
    if len(ordered) > limit:
        lines.append(f"    ... and {len(ordered) - limit} more")
    return "\n".join(lines)
