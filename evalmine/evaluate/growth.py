"""How the dataset itself is doing.

Not "is the model good" but "is the dataset worth trusting": how big it is, how
it is distributed, how much of it a human has looked at, and how *fresh* it is.

Freshness is the number the guide asks for and the one that matters most to this
project's whole argument. A hand-curated golden set goes stale because it stops
reflecting the traffic; the claim here is that mining production keeps it
current. That claim is only checkable if the share of cases drawn from recent
traffic is measured, so it is — from `source_occurred_at`, when the traffic
happened, not `created_at`, when the case was labelled. Re-labelling an old
interaction does not make it fresh.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Sequence

from evalmine.labeling.models import CaseStatus, EvalCase

DEFAULT_FRESHNESS_WINDOW_DAYS = 30


@dataclass(frozen=True, slots=True)
class GrowthPoint:
    day: str
    added: int
    cumulative: int


@dataclass(frozen=True, slots=True)
class GrowthReport:
    total: int
    accepted: int
    in_review: int
    with_source_time: int
    fresh: int
    window_days: int
    by_difficulty: tuple[tuple[str, int], ...] = ()
    by_cluster: tuple[tuple[int, int], ...] = ()
    points: tuple[GrowthPoint, ...] = ()
    oldest_source: datetime | None = None
    newest_source: datetime | None = None

    @property
    def freshness(self) -> float | None:
        """Share of cases drawn from the last `window_days` of traffic.

        Measured over cases that *have* a source timestamp. ``None`` when none
        do — an unmeasurable freshness is not zero freshness, and reporting 0%
        would read as "the dataset is entirely stale".
        """
        if not self.with_source_time:
            return None
        return self.fresh / self.with_source_time

    @property
    def human_reviewed_share(self) -> float | None:
        return self.in_review / self.total if self.total else None


def growth(
    cases: Sequence[EvalCase],
    source_times: dict[str, datetime],
    *,
    now: datetime,
    window_days: int = DEFAULT_FRESHNESS_WINDOW_DAYS,
) -> GrowthReport:
    if not cases:
        return GrowthReport(
            total=0, accepted=0, in_review=0, with_source_time=0, fresh=0,
            window_days=window_days,
        )

    cutoff = now - timedelta(days=window_days)
    known = [source_times[case.case_id] for case in cases if case.case_id in source_times]

    by_difficulty: dict[str, int] = {}
    by_cluster: dict[int, int] = {}
    per_day: dict[str, int] = {}
    for case in cases:
        by_difficulty[case.difficulty.value] = by_difficulty.get(case.difficulty.value, 0) + 1
        by_cluster[case.cluster_id] = by_cluster.get(case.cluster_id, 0) + 1
        day = case.created_at.strftime("%Y-%m-%d")
        per_day[day] = per_day.get(day, 0) + 1

    points: list[GrowthPoint] = []
    running = 0
    for day in sorted(per_day):
        running += per_day[day]
        points.append(GrowthPoint(day=day, added=per_day[day], cumulative=running))

    return GrowthReport(
        total=len(cases),
        accepted=sum(1 for case in cases if case.status is CaseStatus.ACCEPTED),
        in_review=sum(1 for case in cases if case.status is CaseStatus.REVIEW),
        with_source_time=len(known),
        fresh=sum(1 for moment in known if moment >= cutoff),
        window_days=window_days,
        by_difficulty=tuple(sorted(by_difficulty.items(), key=lambda item: (-item[1], item[0]))),
        by_cluster=tuple(sorted(by_cluster.items())),
        points=tuple(points),
        oldest_source=min(known) if known else None,
        newest_source=max(known) if known else None,
    )
