"""How much reviewers agreed, and how much work they got through.

The metric is Cohen's κ, reported next to raw agreement rather than instead of
it. Two reviewers who each approve 95% of what they see agree about 90% of the
time while agreeing on nothing informative — the percentage says they are
aligned, κ says the alignment is what chance would have produced anyway. The gap
between the two figures is the number worth reading.

κ is *undefined* when every annotation is identical: there is no variance for it
to correct against. That is reported as undefined, with the reason, rather than
as 1.0 — which would be the same false comfort in a different costume.
"""

from __future__ import annotations

import statistics
from datetime import datetime
from typing import Sequence

from evalmine.curation.models import AgreementReport, Review, ThroughputStats


def agreement(
    first: str, second: str, reviews: Sequence[Review]
) -> AgreementReport:
    """Agreement between two named reviewers over the cases both judged."""
    by_reviewer = {first: {}, second: {}}
    for review in reviews:
        if review.reviewer in by_reviewer and review.action.is_verdict:
            # Latest verdict wins: a reviewer who changed their mind is
            # represented by what they decided, not by their first instinct.
            by_reviewer[review.reviewer][review.case_id] = review.action.value

    shared = sorted(by_reviewer[first].keys() & by_reviewer[second].keys())
    if not shared:
        return AgreementReport(
            reviewers=(first, second), overlapping=0,
            kappa_note="no case was judged by both reviewers",
        )

    left = [by_reviewer[first][case_id] for case_id in shared]
    right = [by_reviewer[second][case_id] for case_id in shared]
    raw = sum(1 for a, b in zip(left, right) if a == b) / len(shared)

    kappa, note = _kappa(left, right)
    return AgreementReport(
        reviewers=(first, second),
        overlapping=len(shared),
        raw_agreement=raw,
        cohen_kappa=kappa,
        kappa_note=note,
    )


def _kappa(left: list[str], right: list[str]) -> tuple[float | None, str]:
    labels = set(left) | set(right)
    if len(labels) < 2:
        return (
            None,
            "undefined: both reviewers used a single verdict, so there is no "
            "variance to correct for chance against",
        )
    from sklearn.metrics import cohen_kappa_score

    value = float(cohen_kappa_score(left, right))
    if value != value:  # NaN
        return None, "undefined: the verdict distribution admits no chance correction"
    return value, ""


def throughput(
    reviews: Sequence[Review], available_at: dict[str, datetime] | None = None
) -> tuple[ThroughputStats, ...]:
    """Per-reviewer counts, and how long cases waited before being looked at.

    ``available_at`` is when each case became reviewable. Passing the case's
    creation time answers "how long did this sit in the queue", which is the
    throughput question a reviewer's manager actually asks.
    """
    grouped: dict[str, list[Review]] = {}
    for review in reviews:
        grouped.setdefault(review.reviewer, []).append(review)

    rows: list[ThroughputStats] = []
    for reviewer, theirs in grouped.items():
        by_action: dict[str, int] = {}
        for review in theirs:
            by_action[review.action.value] = by_action.get(review.action.value, 0) + 1

        delays: list[float] = []
        for review in theirs:
            available = (available_at or {}).get(review.case_id)
            if available is not None:
                delay = (review.at - available).total_seconds()
                if delay >= 0:
                    delays.append(delay)

        rows.append(
            ThroughputStats(
                reviewer=reviewer,
                reviews=len(theirs),
                resolved=sum(1 for review in theirs if review.action.resolves),
                by_action=tuple(sorted(by_action.items(), key=lambda item: (-item[1], item[0]))),
                median_seconds_to_review=statistics.median(delays) if delays else None,
            )
        )
    # Most productive first, ties by name so two runs cannot disagree on order.
    return tuple(sorted(rows, key=lambda row: (-row.reviews, row.reviewer)))
