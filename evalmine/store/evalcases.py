"""The eval case repository contract, and the serialisation both stores share.

Third instance of the same pattern: a protocol, an in-memory implementation that
round-trips through the shared helpers, a PostgreSQL one, and a single contract
suite both must satisfy. It has caught a real divergence once already (D18).

Embeddings live alongside the case because near-duplicate detection needs them on
every run, and re-embedding the whole dataset each time is a cost that grows with
the thing the project is trying to grow.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol, Sequence

import numpy as np

from evalmine.classify.models import AnomalyKind, Difficulty
from evalmine.core.models import require_aware_utc
from evalmine.labeling.models import (
    Assertion,
    AssertionKind,
    CaseStatus,
    Confidence,
    EvalCase,
    ExpectedBehaviour,
    Golden,
    LabelSet,
    Provenance,
    ReviewItem,
)


class EvalCaseRepositoryError(Exception):
    """Base class for eval case store failures."""


@dataclass(frozen=True, slots=True)
class DatasetStats:
    total: int
    accepted: int
    in_review: int
    adversarial: int
    rules_decided: int
    mean_confidence: float
    by_difficulty: tuple[tuple[str, int], ...]
    by_behaviour: tuple[tuple[str, int], ...]
    per_cluster: tuple[tuple[int, int], ...]


class EvalCaseRepository(Protocol):
    def add(self, case: EvalCase, *, embedding: np.ndarray | None, embedder: str) -> bool:
        """Store a case. ``False`` if its ``case_id`` is already held."""
        ...

    def update(self, case: EvalCase) -> bool:
        """Replace a stored case. ``False`` if it is not there.

        Deliberately distinct from ``add``, which is first-write-wins. Curation
        is the one place a stored case is *meant* to change, and giving that its
        own verb keeps the idempotency guarantee intact everywhere else.
        """
        ...

    def get(self, case_id: str) -> EvalCase | None:
        ...

    def count(self) -> int:
        ...

    def cases(
        self,
        *,
        status: CaseStatus | None = None,
        difficulty: Difficulty | None = None,
        cluster_id: int | None = None,
        limit: int | None = None,
    ) -> list[EvalCase]:
        ...

    def embeddings(self, embedder: str) -> list[tuple[str, np.ndarray]]:
        """Stored vectors for one embedder, for near-duplicate comparison."""
        ...

    def cases_per_cluster(self) -> dict[int, int]:
        ...

    def stats(self) -> DatasetStats:
        ...

    def enqueue_review(self, item: ReviewItem, *, at: datetime) -> bool:
        ...

    def review_queue(self, *, include_resolved: bool = False) -> list[ReviewItem]:
        ...

    def resolve_review(self, case_id: str) -> bool:
        ...


def case_to_row(
    case: EvalCase, *, embedding: np.ndarray | None, embedder: str
) -> dict[str, Any]:
    return {
        "case_id": case.case_id,
        "log_id": case.log_id,
        "source_run_id": case.source_run_id,
        "created_at": require_aware_utc(case.created_at, "created_at"),
        "prompt": case.prompt,
        "system_prompt": case.system_prompt,
        "cluster_id": case.cluster_id,
        "cluster_label": case.cluster_label,
        "difficulty": case.difficulty.value,
        "anomalies": [kind.value for kind in case.anomalies],
        "expected_quality": case.labels.expected_quality,
        "expected_behaviour": case.labels.expected_behaviour.value,
        "behaviour_provenance": case.labels.behaviour_provenance.value,
        "must_contain": [_assertion_json(a) for a in case.labels.must_contain],
        "must_not_contain": [_assertion_json(a) for a in case.labels.must_not_contain],
        "golden": {
            "reference": case.golden.reference,
            "rubric": list(case.golden.rubric),
            "reasoning": case.golden.reasoning,
            "model": case.golden.model,
            "source_verified": case.golden.source_verified,
        },
        "confidence": {
            "score_agreement": case.labels.confidence.score_agreement,
            "behaviour_agreement": case.labels.confidence.behaviour_agreement,
            "runs": case.labels.confidence.runs,
        },
        "status": case.status.value,
        "embedding": None if embedding is None else [float(value) for value in embedding],
        "embedder": embedder,
    }


def case_from_row(row: dict[str, Any]) -> EvalCase:
    confidence = row["confidence"] or {}
    golden = row["golden"] or {}
    return EvalCase(
        case_id=row["case_id"],
        log_id=row["log_id"],
        source_run_id=row["source_run_id"],
        created_at=row["created_at"],
        prompt=row["prompt"],
        system_prompt=row["system_prompt"],
        cluster_id=row["cluster_id"],
        cluster_label=row["cluster_label"],
        difficulty=Difficulty(row["difficulty"]),
        anomalies=tuple(AnomalyKind(kind) for kind in row["anomalies"] or ()),
        status=CaseStatus(row["status"]),
        labels=LabelSet(
            expected_quality=row["expected_quality"],
            expected_behaviour=ExpectedBehaviour(row["expected_behaviour"]),
            behaviour_provenance=Provenance(row["behaviour_provenance"]),
            confidence=Confidence(
                score_agreement=confidence.get("score_agreement", 0.0),
                behaviour_agreement=confidence.get("behaviour_agreement", 0.0),
                runs=confidence.get("runs", 1),
            ),
            must_contain=tuple(
                _assertion_from(item, AssertionKind.MUST_CONTAIN)
                for item in row["must_contain"] or ()
            ),
            must_not_contain=tuple(
                _assertion_from(item, AssertionKind.MUST_NOT_CONTAIN)
                for item in row["must_not_contain"] or ()
            ),
        ),
        golden=Golden(
            reference=golden.get("reference", ""),
            rubric=tuple(golden.get("rubric", ())),
            reasoning=golden.get("reasoning", ""),
            model=golden.get("model", ""),
            source_verified=golden.get("source_verified"),
        ),
    )


def review_to_row(item: ReviewItem, *, at: datetime) -> dict[str, Any]:
    return {
        "case_id": item.case_id,
        "log_id": item.log_id,
        "queued_at": require_aware_utc(at, "queued_at"),
        "reason": item.reason,
        "confidence": {
            "score_agreement": item.confidence.score_agreement,
            "behaviour_agreement": item.confidence.behaviour_agreement,
            "runs": item.confidence.runs,
        },
        "run_scores": list(item.run_scores),
        "similar_case_ids": list(item.similar_case_ids),
        "resolved": False,
    }


def review_from_row(row: dict[str, Any]) -> ReviewItem:
    confidence = row["confidence"] or {}
    return ReviewItem(
        case_id=row["case_id"],
        log_id=row["log_id"],
        reason=row["reason"],
        confidence=Confidence(
            score_agreement=confidence.get("score_agreement", 0.0),
            behaviour_agreement=confidence.get("behaviour_agreement", 0.0),
            runs=confidence.get("runs", 1),
        ),
        run_scores=tuple(row["run_scores"] or ()),
        similar_case_ids=tuple(row["similar_case_ids"] or ()),
    )


def summarise(rows: Sequence[dict[str, Any]]) -> DatasetStats:
    """Aggregate stored rows. Shared, so the two stores cannot disagree."""
    if not rows:
        return DatasetStats(0, 0, 0, 0, 0, 0.0, (), (), ())

    by_difficulty: dict[str, int] = {}
    by_behaviour: dict[str, int] = {}
    per_cluster: dict[int, int] = {}
    confidences: list[float] = []
    for row in rows:
        by_difficulty[row["difficulty"]] = by_difficulty.get(row["difficulty"], 0) + 1
        by_behaviour[row["expected_behaviour"]] = (
            by_behaviour.get(row["expected_behaviour"], 0) + 1
        )
        per_cluster[row["cluster_id"]] = per_cluster.get(row["cluster_id"], 0) + 1
        confidence = row["confidence"] or {}
        confidences.append(
            min(
                confidence.get("score_agreement", 0.0),
                confidence.get("behaviour_agreement", 0.0),
            )
        )

    def rank(counts: dict[str, int]) -> tuple[tuple[str, int], ...]:
        return tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    return DatasetStats(
        total=len(rows),
        accepted=sum(1 for row in rows if row["status"] == CaseStatus.ACCEPTED.value),
        in_review=sum(1 for row in rows if row["status"] == CaseStatus.REVIEW.value),
        adversarial=sum(1 for row in rows if row["difficulty"] == Difficulty.ADVERSARIAL.value),
        rules_decided=sum(
            1 for row in rows if row["behaviour_provenance"] == Provenance.RULES.value
        ),
        mean_confidence=sum(confidences) / len(confidences),
        by_difficulty=rank(by_difficulty),
        by_behaviour=rank(by_behaviour),
        per_cluster=tuple(sorted(per_cluster.items())),
    )


def _assertion_json(assertion: Assertion) -> dict[str, str]:
    return {"text": assertion.text, "provenance": assertion.provenance.value}


def _assertion_from(item: Any, kind: AssertionKind) -> Assertion:
    if isinstance(item, str):
        return Assertion(text=item, kind=kind)
    return Assertion(
        text=item["text"],
        kind=kind,
        provenance=Provenance(item.get("provenance", Provenance.MODEL.value)),
    )
