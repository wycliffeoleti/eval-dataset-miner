"""Turns annotations into labelled eval cases.

The order of the gates is the design, and each one exists to stop a different
kind of bad case reaching the dataset:

1. **golden** — no reference or rubric means nothing to assert against, so there
   is no test to build.
2. **consistency** — a case whose reference fails its own assertions would fail
   every model forever, and look like a model problem every time.
3. **confidence** — a case the labelling runs disagreed about goes to a human
   rather than into the dataset on the strength of one lucky sample.
4. **near-duplicate** — a case restating one already stored costs inference on
   every future eval run and adds no coverage.

A case rejected by gate 2 still goes to review rather than being discarded: an
incoherent case is a signal about the labeller, and silently dropping it hides
the one thing worth knowing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from evalmine.classify.models import Annotation, Cluster
from evalmine.clock import Clock, SystemClock
from evalmine.core.models import InteractionLog
from evalmine.embedding.base import Embedder
from evalmine.labeling.consistency import check
from evalmine.labeling.coverage import ClusterCoverage, coverage
from evalmine.labeling.dedup import DEFAULT_THRESHOLD, find_near_duplicate
from evalmine.labeling.golden import GoldenWriter
from evalmine.labeling.labeler import Labeler
from evalmine.labeling.models import (
    CaseStatus,
    EvalCase,
    ReviewItem,
    case_id_for,
)
from evalmine.store.evalcases import EvalCaseRepository

DEFAULT_CONFIDENCE_THRESHOLD = 0.75


@dataclass(frozen=True, slots=True)
class LabelReport:
    considered: int = 0
    accepted: int = 0
    queued_for_review: int = 0
    duplicates: int = 0
    already_present: int = 0
    no_golden: int = 0
    inconsistent: int = 0
    low_confidence: int = 0
    rejection_samples: tuple[str, ...] = field(default=())

    @property
    def produced(self) -> int:
        return self.accepted + self.queued_for_review

    def summary(self) -> str:
        return (
            f"considered {self.considered} | accepted {self.accepted} | "
            f"review {self.queued_for_review} | duplicates {self.duplicates} | "
            f"already present {self.already_present} | no golden {self.no_golden} | "
            f"inconsistent {self.inconsistent} | low confidence {self.low_confidence}"
        )


class LabelPipeline:
    def __init__(
        self,
        repository: EvalCaseRepository,
        *,
        labeler: Labeler,
        golden_writer: GoldenWriter,
        embedder: Embedder,
        clock: Clock | None = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        duplicate_threshold: float = DEFAULT_THRESHOLD,
        keep_samples: int = 10,
    ) -> None:
        self._repository = repository
        self._labeler = labeler
        self._golden_writer = golden_writer
        self._embedder = embedder
        self._clock = clock or SystemClock()
        self._confidence_threshold = confidence_threshold
        self._duplicate_threshold = duplicate_threshold
        self._keep_samples = keep_samples

    def label(
        self,
        pairs: Sequence[tuple[InteractionLog, Annotation]],
        *,
        cluster_labels: dict[int, str] | None = None,
    ) -> LabelReport:
        now = self._clock.now()
        labels_by_cluster = cluster_labels or {}
        counts = {
            "accepted": 0, "review": 0, "duplicates": 0, "already": 0,
            "no_golden": 0, "inconsistent": 0, "low_confidence": 0,
        }
        samples: list[str] = []

        def note(message: str) -> None:
            if len(samples) < self._keep_samples:
                samples.append(message)

        # Loaded once per run rather than per case: the vector set only grows
        # within a run, and re-reading it for each case turns an O(n) pass into
        # an O(n^2) one against the database.
        known = self._repository.embeddings(self._embedder.name)

        for log, annotation in pairs:
            case_id = case_id_for(
                log.log_id, self._labeler.labeler_id, self._labeler.prompt_version
            )
            if self._repository.get(case_id) is not None:
                counts["already"] += 1
                continue

            golden = self._golden_writer.write(log)
            if golden is None:
                counts["no_golden"] += 1
                note(f"{case_id[:12]}…: no reference or rubric could be generated")
                continue

            labels, runs = self._labeler.label(log, annotation, golden)
            consistency = check(labels, golden)
            confident = labels.confidence.is_high(self._confidence_threshold)

            vector = self._embedder.embed([log.user_prompt])[0]
            duplicate = find_near_duplicate(
                vector, known, threshold=self._duplicate_threshold
            )
            if duplicate is not None:
                counts["duplicates"] += 1
                note(
                    f"{case_id[:12]}…: near-duplicate of {duplicate.case_id[:12]}… "
                    f"at {duplicate.similarity:.3f}"
                )
                continue

            if not consistency.ok:
                counts["inconsistent"] += 1
                note(f"{case_id[:12]}…: {consistency.reason}")
            elif not confident:
                counts["low_confidence"] += 1

            status = (
                CaseStatus.ACCEPTED
                if consistency.ok and confident
                else CaseStatus.REVIEW
            )
            case = EvalCase(
                case_id=case_id,
                log_id=log.log_id,
                source_run_id=annotation.run_id,
                created_at=now,
                prompt=log.user_prompt,
                system_prompt=log.system_prompt,
                cluster_id=annotation.cluster_id,
                cluster_label=labels_by_cluster.get(annotation.cluster_id, ""),
                difficulty=annotation.difficulty,
                anomalies=annotation.anomalies,
                labels=labels,
                golden=golden,
                status=status,
            )
            self._repository.add(case, embedding=vector, embedder=self._embedder.name)
            known.append((case_id, vector))

            if status is CaseStatus.ACCEPTED:
                counts["accepted"] += 1
            else:
                counts["review"] += 1
                self._repository.enqueue_review(
                    ReviewItem(
                        case_id=case_id,
                        log_id=log.log_id,
                        reason=(
                            consistency.reason
                            if not consistency.ok
                            else f"labelling runs disagreed "
                            f"(confidence {labels.confidence.value:.2f})"
                        ),
                        confidence=labels.confidence,
                        run_scores=tuple(run.score for run in runs),
                    ),
                    at=now,
                )

        return LabelReport(
            considered=len(pairs),
            accepted=counts["accepted"],
            queued_for_review=counts["review"],
            duplicates=counts["duplicates"],
            already_present=counts["already"],
            no_golden=counts["no_golden"],
            inconsistent=counts["inconsistent"],
            low_confidence=counts["low_confidence"],
            rejection_samples=tuple(samples),
        )

    def coverage(self, clusters: Sequence[Cluster]) -> tuple[ClusterCoverage, ...]:
        return coverage(clusters, self._repository.cases_per_cluster())


def as_json(case: EvalCase) -> dict:
    """The exported shape of a test case — what a Phase 4 runner would consume."""
    return {
        "case_id": case.case_id,
        "log_id": case.log_id,
        "prompt": case.prompt,
        "system_prompt": case.system_prompt,
        "cluster_id": case.cluster_id,
        "cluster_label": case.cluster_label,
        "difficulty": case.difficulty.value,
        "anomalies": [kind.value for kind in case.anomalies],
        "status": case.status.value,
        "expected": {
            "quality": case.labels.expected_quality,
            "behaviour": case.labels.expected_behaviour.value,
            "behaviour_decided_by": case.labels.behaviour_provenance.value,
            "must_contain": [a.text for a in case.labels.must_contain],
            "must_not_contain": [a.text for a in case.labels.must_not_contain],
        },
        "golden": {
            "reference": case.golden.reference,
            "rubric": list(case.golden.rubric),
            "model": case.golden.model,
            "source_verified": case.golden.source_verified,
        },
        "confidence": {
            "value": round(case.labels.confidence.value, 4),
            "score_agreement": round(case.labels.confidence.score_agreement, 4),
            "behaviour_agreement": round(case.labels.confidence.behaviour_agreement, 4),
            "runs": case.labels.confidence.runs,
        },
    }
