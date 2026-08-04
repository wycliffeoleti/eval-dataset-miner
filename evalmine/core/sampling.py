"""Three ways to choose which production logs become eval candidates.

You don't need every log entry, you need a representative sample. Uniform gives
baseline diversity, stratified guarantees every segment is represented however
small, and signal-boosted oversamples the interactions that went wrong — which
are the ones worth turning into eval cases.

Every mode is **order-independent and reproducible**. Each record's draw is keyed
on a hash of its own ``log_id`` and the run seed, not on its position in the
input, so the same seed over the same set of records selects the same sample
whatever order the store happened to return them in. That is what makes a
sampling run something you can cite in a report and reproduce a month later.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from evalmine.core.models import InteractionLog

#: Fields a stratified run may split on.
STRATUM_KEYS = ("feature", "model", "status", "provider", "environment", "synthetic")


class SamplingMode(str, Enum):
    UNIFORM = "uniform"
    STRATIFIED = "stratified"
    SIGNAL_BOOSTED = "signal_boosted"


@dataclass(frozen=True, slots=True)
class SignalWeights:
    """How much each kind of trouble raises a record's chance of selection.

    ``base`` is deliberately non-zero. A boosted sample that can never select a
    healthy interaction produces an eval set made entirely of known failures,
    and such a set can only ever detect a fix — never a regression.
    """

    base: float = 1.0
    thumbs_down: float = 6.0
    edited: float = 3.0
    retried: float = 4.0
    regenerated: float = 2.0
    failed: float = 5.0
    content_filtered: float = 6.0
    slow: float = 3.0


@dataclass(frozen=True, slots=True)
class SamplingPlan:
    mode: SamplingMode
    size: int
    seed: int
    strata: tuple[str, ...] = ("feature", "model", "status")
    weights: SignalWeights = SignalWeights()
    latency_percentile: float = 0.9

    def __post_init__(self) -> None:
        if self.size < 0:
            raise ValueError("sample size must not be negative")
        if not 0.0 <= self.latency_percentile <= 1.0:
            raise ValueError("latency_percentile must be a fraction between 0 and 1")
        if self.mode is SamplingMode.STRATIFIED:
            if not self.strata:
                raise ValueError("a stratified plan needs at least one key in strata")
            for key in self.strata:
                if key not in STRATUM_KEYS:
                    raise ValueError(
                        f"unknown stratum key {key!r}; choose from {', '.join(STRATUM_KEYS)}"
                    )


def percentile(values: Sequence[float], fraction: float) -> float | None:
    """Linear-interpolated percentile. ``None`` for an empty input."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return float(ordered[lower]) * (1 - weight) + float(ordered[upper]) * weight


def stratum_of(log: InteractionLog, keys: Sequence[str]) -> tuple[str, ...]:
    values = []
    for key in keys:
        value = getattr(log, key)
        values.append(value.value if hasattr(value, "value") else str(value))
    return tuple(values)


def signal_score(log: InteractionLog, weights: SignalWeights, *, slow_above_ms: float) -> float:
    score = weights.base
    if log.feedback.thumbs.value == "down":
        score += weights.thumbs_down
    if log.feedback.edited:
        score += weights.edited
    if log.feedback.retry_of is not None:
        score += weights.retried
    if log.feedback.regenerations > 0:
        score += weights.regenerated
    if log.status.value == "content_filtered":
        score += weights.content_filtered
    elif log.status.is_failure:
        score += weights.failed
    # Strictly greater, not >=. Real latency distributions are full of ties, and
    # in a corpus where most calls land on the same round number the p90 *is*
    # that number -- ">=" would then mark every record slow and flatten the
    # weights into no boost at all.
    if log.latency_ms > slow_above_ms:
        score += weights.slow
    return score


def _draw(seed: int, log_id: str, tag: str = "") -> float:
    """A stable pseudo-random number in [0, 1) for one record in one run.

    Derived from the record's identity rather than drawn from a stream, which is
    what makes every mode independent of input order.
    """
    digest = hashlib.sha256(f"{seed}:{tag}:{log_id}".encode("utf-8")).digest()
    return struct.unpack(">Q", digest[:8])[0] / float(1 << 64)


def _chronological(logs: Sequence[InteractionLog]) -> list[InteractionLog]:
    return sorted(logs, key=lambda log: (log.occurred_at, log.log_id))


def sample(population: Sequence[InteractionLog], plan: SamplingPlan) -> list[InteractionLog]:
    if plan.size == 0 or not population:
        return []
    if plan.size >= len(population):
        return _chronological(population)
    if plan.mode is SamplingMode.UNIFORM:
        selected = _uniform(population, plan.size, plan.seed)
    elif plan.mode is SamplingMode.STRATIFIED:
        selected = _stratified(population, plan)
    else:
        selected = _signal_boosted(population, plan)
    return _chronological(selected)


def _uniform(
    population: Sequence[InteractionLog], size: int, seed: int, tag: str = ""
) -> list[InteractionLog]:
    ranked = sorted(population, key=lambda log: (_draw(seed, log.log_id, tag), log.log_id))
    return ranked[:size]


def _stratified(population: Sequence[InteractionLog], plan: SamplingPlan) -> list[InteractionLog]:
    groups: dict[tuple[str, ...], list[InteractionLog]] = {}
    for log in population:
        groups.setdefault(stratum_of(log, plan.strata), []).append(log)

    quotas = _allocate(
        {key: len(members) for key, members in groups.items()},
        plan.size,
        floor=1 if plan.size >= len(groups) else 0,
    )
    selected: list[InteractionLog] = []
    for key, quota in quotas.items():
        if quota:
            selected.extend(_uniform(groups[key], quota, plan.seed, tag="|".join(key)))
    return selected


def _allocate(sizes: dict[tuple[str, ...], int], total: int, *, floor: int) -> dict:
    """Split ``total`` across strata proportionally, summing to exactly ``total``.

    Largest-remainder rather than naive rounding, because rounding each quota
    independently loses or gains records and the caller asked for a number.

    ``floor`` guarantees every non-empty stratum gets at least one place, which
    is the whole reason to stratify: proportional rounding alone gives a stratum
    holding 0.5% of traffic a quota of zero, and the rare segment the eval set
    most needs disappears. It is dropped when there are more strata than places,
    since the guarantee is then unsatisfiable.
    """
    population = sum(sizes.values())
    if population == 0:
        return {key: 0 for key in sizes}

    quotas: dict[tuple[str, ...], int] = {}
    remainders: list[tuple[float, tuple[str, ...]]] = []
    for key, size in sizes.items():
        exact = total * size / population
        quotas[key] = max(floor, int(exact)) if size else 0
        remainders.append((exact - int(exact), key))

    # Hand out the places left over by flooring, largest fractional part first,
    # ties broken by stratum key so two runs cannot disagree.
    remainders.sort(key=lambda item: (-item[0], item[1]))
    while sum(quotas.values()) < total:
        progressed = False
        for _, key in remainders:
            if sum(quotas.values()) >= total:
                break
            if quotas[key] < sizes[key]:
                quotas[key] += 1
                progressed = True
        if not progressed:
            break

    # Flooring and the surplus pass can both overshoot: a stratum may have been
    # given more places than it has records, or more than its share. Take the
    # excess back from the largest quotas first.
    while sum(quotas.values()) > total:
        for key in sorted(quotas, key=lambda k: (-quotas[k], k)):
            if sum(quotas.values()) <= total:
                break
            if quotas[key] > 0:
                quotas[key] -= 1
    for key in quotas:
        quotas[key] = min(quotas[key], sizes[key])
    return quotas


def _signal_boosted(
    population: Sequence[InteractionLog], plan: SamplingPlan
) -> list[InteractionLog]:
    slow_above = percentile([log.latency_ms for log in population], plan.latency_percentile)
    if slow_above is None:
        slow_above = float("inf")

    # Efraimidis-Spirakis: with key = u ** (1 / weight) for u uniform in (0, 1),
    # taking the largest keys is exact weighted sampling without replacement.
    # Drawing u from the record's identity keeps it order-independent.
    def key(log: InteractionLog) -> tuple[float, str]:
        weight = signal_score(log, plan.weights, slow_above_ms=slow_above)
        draw = max(_draw(plan.seed, log.log_id, "signal"), 1e-12)
        return (draw ** (1.0 / weight), log.log_id)

    return sorted(population, key=key, reverse=True)[: plan.size]
