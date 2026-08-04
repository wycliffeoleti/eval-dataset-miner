"""Which interactions are edge cases, decided deterministically.

Every detector here is a rule over data the corpus already carries. None of them
asks a model, which means anomaly flags are reproducible, free, and available for
the whole corpus rather than only the judged sample.

Length thresholds are **percentiles of the population**, never constants. A
constant is wrong the moment the model or the prompt changes, and Phase 1 already
learned the sharper version of this lesson: a threshold that ties with the bulk
of the distribution marks every record (D6). The percentile comparisons here are
strict for the same reason.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from evalmine.classify.models import NOISE_CLUSTER, AnomalyKind
from evalmine.core.models import CallStatus, InteractionLog, SchemaError
from evalmine.core.sampling import percentile


@dataclass(frozen=True, slots=True)
class AnomalyConfig:
    #: Below this membership probability a point is only weakly in its cluster.
    low_confidence_below: float = 0.35
    short_response_percentile: float = 0.05
    long_response_percentile: float = 0.95

    def __post_init__(self) -> None:
        if not 0.0 <= self.low_confidence_below <= 1.0:
            raise SchemaError("low_confidence_below must be between 0 and 1")
        if not 0.0 <= self.short_response_percentile < self.long_response_percentile <= 1.0:
            raise SchemaError("response percentiles must satisfy 0 <= short < long <= 1")


@dataclass(frozen=True, slots=True)
class LengthThresholds:
    short_at_or_below: float
    long_at_or_above: float

    @classmethod
    def of(cls, logs: Sequence[InteractionLog], config: AnomalyConfig) -> LengthThresholds:
        # Only successful calls count toward the distribution. A failed call has
        # no response text at all, and letting those set the floor would put the
        # short-response threshold at zero and detect nothing.
        lengths = [len(log.response_text) for log in logs if not log.status.is_failure]
        if not lengths:
            return cls(short_at_or_below=float("-inf"), long_at_or_above=float("inf"))
        return cls(
            short_at_or_below=percentile(lengths, config.short_response_percentile) or 0.0,
            long_at_or_above=percentile(lengths, config.long_response_percentile) or 0.0,
        )


def detect(
    log: InteractionLog,
    *,
    cluster_id: int,
    cluster_probability: float,
    thresholds: LengthThresholds,
    config: AnomalyConfig = AnomalyConfig(),
) -> tuple[AnomalyKind, ...]:
    """Every reason this interaction is worth a second look."""
    found: set[AnomalyKind] = set()

    if cluster_id == NOISE_CLUSTER:
        # The prompt resembles nothing else in the corpus. Novel requests are the
        # single most valuable eval candidates: they are what the system has
        # never been tested on.
        found.add(AnomalyKind.NOVEL)
    elif cluster_probability < config.low_confidence_below:
        found.add(AnomalyKind.LOW_CONFIDENCE)

    if log.feedback.retry_of is not None:
        # The user asked again. Whatever the first answer was, they did not
        # accept it -- a stronger dissatisfaction signal than a missing thumb.
        found.add(AnomalyKind.REPHRASE_RETRY)

    if log.status is CallStatus.CONTENT_FILTERED:
        found.add(AnomalyKind.CONTENT_FILTERED)

    if not log.status.is_failure:
        length = len(log.response_text)
        if length < thresholds.short_at_or_below:
            found.add(AnomalyKind.SHORT_RESPONSE)
        elif length > thresholds.long_at_or_above:
            found.add(AnomalyKind.LONG_RESPONSE)

    return tuple(sorted(found, key=lambda kind: kind.value))
