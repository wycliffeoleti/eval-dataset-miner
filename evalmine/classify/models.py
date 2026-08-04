"""The vocabulary of a classified interaction.

One `Annotation` per log per run. Runs are versioned because cluster ids are only
meaningful within the run that produced them: re-clustering with a different
`min_cluster_size` renumbers everything, and silently overwriting the previous
numbering would corrupt any history built on it.

As in Phase 1, the invariants that matter are enforced at construction rather
than trusted to callers — a score outside 1–5 or a probability outside 0–1 is a
programming error, and finding it at the point it is created is much cheaper than
finding it in an aggregate three stages later.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from evalmine.core.models import SchemaError, require_aware_utc

#: HDBSCAN's label for a point that belongs to no cluster.
NOISE_CLUSTER = -1


class AnomalyKind(str, Enum):
    """Why an interaction is an edge case. Every one is computed deterministically."""

    NOVEL = "novel"
    LOW_CONFIDENCE = "low_confidence"
    REPHRASE_RETRY = "rephrase_retry"
    SHORT_RESPONSE = "short_response"
    LONG_RESPONSE = "long_response"
    CONTENT_FILTERED = "content_filtered"


class Difficulty(str, Enum):
    SIMPLE = "simple"
    MODERATE = "moderate"
    HARD = "hard"
    ADVERSARIAL = "adversarial"


class Polarity(str, Enum):
    """What kind of test case an interaction becomes.

    A high-quality interaction becomes a positive case — verify the model keeps
    doing this well. A low-quality one becomes a negative case — verify a future
    model fixes it. The middle is deliberately neither: a 3 asserts nothing
    useful in either direction, and forcing it into one would put noise into the
    eval set.
    """

    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    UNSCORED = "unscored"


class DifficultySource(str, Enum):
    FEATURES = "features"
    JUDGE = "judge"


def _require_score(value: int, label: str) -> int:
    if not 1 <= value <= 5:
        raise SchemaError(f"{label} must be between 1 and 5; got {value}")
    return value


@dataclass(frozen=True, slots=True)
class QualityVerdict:
    """One assessment of one response.

    Carries the judge's identity and the prompt version alongside the scores.
    Without both, a corpus judged by two models over its lifetime is
    indistinguishable from one judged consistently, and the scores cannot be
    compared across runs.
    """

    score: int
    helpful: int
    accurate: int
    complete: int
    rationale: str
    judge_id: str
    prompt_version: str

    def __post_init__(self) -> None:
        _require_score(self.score, "score")
        _require_score(self.helpful, "helpful")
        _require_score(self.accurate, "accurate")
        _require_score(self.complete, "complete")
        if not self.judge_id.strip():
            raise SchemaError("judge_id must not be blank")
        if not self.prompt_version.strip():
            raise SchemaError("prompt_version must not be blank")

    @property
    def polarity(self) -> Polarity:
        if self.score >= 4:
            return Polarity.POSITIVE
        if self.score <= 2:
            return Polarity.NEGATIVE
        return Polarity.NEUTRAL


@dataclass(frozen=True, slots=True)
class Cluster:
    cluster_id: int
    label: str
    size: int
    terms: tuple[str, ...] = ()
    representatives: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.size < 0:
            raise SchemaError("cluster size must not be negative")
        if not self.label.strip():
            raise SchemaError("a cluster must have a label")

    @property
    def is_noise(self) -> bool:
        return self.cluster_id == NOISE_CLUSTER


@dataclass(frozen=True, slots=True)
class Annotation:
    log_id: str
    run_id: str
    cluster_id: int
    cluster_probability: float
    difficulty: Difficulty
    difficulty_source: DifficultySource
    anomalies: tuple[AnomalyKind, ...] = ()
    quality: QualityVerdict | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.cluster_probability <= 1.0:
            raise SchemaError(
                f"cluster_probability must be between 0 and 1; got {self.cluster_probability}"
            )
        if not self.log_id.strip() or not self.run_id.strip():
            raise SchemaError("log_id and run_id must not be blank")
        # Sorted and deduplicated so two runs over the same data produce
        # byte-identical rows. Detector order is an implementation detail and
        # must not leak into stored state.
        object.__setattr__(
            self, "anomalies", tuple(sorted(set(self.anomalies), key=lambda kind: kind.value))
        )

    @property
    def polarity(self) -> Polarity:
        return self.quality.polarity if self.quality else Polarity.UNSCORED

    @property
    def is_edge_case(self) -> bool:
        return bool(self.anomalies) or self.difficulty is Difficulty.ADVERSARIAL


@dataclass(frozen=True, slots=True)
class ClassificationRun:
    """The parameters a set of annotations was produced under.

    Everything here changes the output, so everything here is part of the run's
    identity. A run whose embedder is unrecorded cannot be compared with any
    other run, which makes its annotations un-poolable.
    """

    run_id: str
    created_at: datetime
    embedder: str
    judge: str
    prompt_version: str
    min_cluster_size: int
    sample_size: int
    seed: int
    sampling_mode: str = "signal_boosted"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "created_at", require_aware_utc(self.created_at, "created_at")
        )
        if not self.run_id.strip():
            raise SchemaError("run_id must not be blank")
        if self.min_cluster_size < 2:
            raise SchemaError("min_cluster_size must be at least 2")
        if self.sample_size < 0:
            raise SchemaError("sample_size must not be negative")
