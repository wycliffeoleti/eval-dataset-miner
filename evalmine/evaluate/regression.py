"""Comparing one eval run against a baseline.

The early-warning question is not "what is the pass rate" — it is "what changed".
A run at 82% tells you nothing on its own; a run at 82% with four cases that used
to pass and now fail tells you where to look.

Cases present in only one of the two runs are reported separately rather than
counted as changes. The dataset grows between runs by design, and a new case that
fails has not *regressed* — it was never passing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from evalmine.evaluate.models import Breakdown, EvalResult, EvalRun, Verdict

#: Quality is judged, so small movements are noise. Only a change of a full
#: point or more is worth a line in a report.
DEFAULT_SCORE_THRESHOLD = 1.0
#: A category whose pass rate moved less than this is not a shift.
DEFAULT_CATEGORY_THRESHOLD = 0.10


@dataclass(frozen=True, slots=True)
class CaseChange:
    case_id: str
    before: Verdict
    after: Verdict
    detail: str = ""


@dataclass(frozen=True, slots=True)
class ScoreChange:
    case_id: str
    before: float
    after: float

    @property
    def delta(self) -> float:
        return self.after - self.before


@dataclass(frozen=True, slots=True)
class CategoryShift:
    name: str
    before: float
    after: float

    @property
    def delta(self) -> float:
        return self.after - self.before


@dataclass(frozen=True, slots=True)
class RegressionReport:
    run: EvalRun
    baseline: EvalRun
    new_failures: tuple[CaseChange, ...] = ()
    new_passes: tuple[CaseChange, ...] = ()
    score_changes: tuple[ScoreChange, ...] = ()
    category_shifts: tuple[CategoryShift, ...] = ()
    unchanged: int = 0
    only_in_run: tuple[str, ...] = ()
    only_in_baseline: tuple[str, ...] = ()

    @property
    def has_regressions(self) -> bool:
        return bool(self.new_failures)

    @property
    def compared(self) -> int:
        return self.unchanged + len(self.new_failures) + len(self.new_passes)

    def summary(self) -> str:
        return (
            f"{len(self.new_failures)} new failure(s), {len(self.new_passes)} new pass(es), "
            f"{len(self.score_changes)} score change(s), "
            f"{len(self.category_shifts)} category shift(s) "
            f"over {self.compared} shared case(s)"
        )


def compare(
    run: EvalRun,
    results: Sequence[EvalResult],
    baseline: EvalRun,
    baseline_results: Sequence[EvalResult],
    *,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    category_threshold: float = DEFAULT_CATEGORY_THRESHOLD,
) -> RegressionReport:
    current = {result.case_id: result for result in results}
    before = {result.case_id: result for result in baseline_results}
    shared = current.keys() & before.keys()

    new_failures: list[CaseChange] = []
    new_passes: list[CaseChange] = []
    score_changes: list[ScoreChange] = []
    unchanged = 0

    for case_id in sorted(shared):
        was, now = before[case_id], current[case_id]
        if was.verdict is now.verdict:
            unchanged += 1
        elif now.verdict is Verdict.FAIL and was.verdict is Verdict.PASS:
            new_failures.append(
                CaseChange(case_id, was.verdict, now.verdict, now.failure_detail)
            )
        elif now.verdict is Verdict.PASS and was.verdict is Verdict.FAIL:
            new_passes.append(CaseChange(case_id, was.verdict, now.verdict))
        else:
            # A move to or from indeterminate. Real, but not a regression: the
            # dataset's checkability changed, not the model's behaviour.
            unchanged += 1

        if was.quality_score is not None and now.quality_score is not None:
            if abs(now.quality_score - was.quality_score) >= score_threshold:
                score_changes.append(
                    ScoreChange(case_id, was.quality_score, now.quality_score)
                )

    return RegressionReport(
        run=run,
        baseline=baseline,
        new_failures=tuple(new_failures),
        new_passes=tuple(new_passes),
        score_changes=tuple(score_changes),
        category_shifts=_category_shifts(
            results, baseline_results, threshold=category_threshold
        ),
        unchanged=unchanged,
        only_in_run=tuple(sorted(current.keys() - before.keys())),
        only_in_baseline=tuple(sorted(before.keys() - current.keys())),
    )


def _category_shifts(
    results: Sequence[EvalResult],
    baseline_results: Sequence[EvalResult],
    *,
    threshold: float,
) -> tuple[CategoryShift, ...]:
    """Per-difficulty and per-cluster pass-rate movement.

    A category-level shift can be visible when no single case flipped enough to
    stand out — three cases moving in the same direction in one cluster is a
    signal that three unrelated flips are not.
    """
    shifts: list[CategoryShift] = []
    for label, key in (("difficulty", lambda r: r.difficulty.value),
                       ("cluster", lambda r: f"cluster {r.cluster_id}")):
        now = _rates(results, key)
        was = _rates(baseline_results, key)
        for name in sorted(now.keys() & was.keys()):
            delta = now[name] - was[name]
            if abs(delta) >= threshold:
                shifts.append(CategoryShift(f"{label} {name}", was[name], now[name]))
    # Largest drop first: the thing most worth looking at.
    return tuple(sorted(shifts, key=lambda shift: shift.delta))


def _rates(results: Sequence[EvalResult], key) -> dict[str, float]:
    grouped: dict[str, list[EvalResult]] = {}
    for result in results:
        grouped.setdefault(key(result), []).append(result)
    rates: dict[str, float] = {}
    for name, members in grouped.items():
        breakdown = Breakdown(
            name=name,
            passed=sum(1 for r in members if r.verdict is Verdict.PASS),
            failed=sum(1 for r in members if r.verdict is Verdict.FAIL),
            indeterminate=sum(1 for r in members if r.verdict is Verdict.INDETERMINATE),
        )
        if breakdown.pass_rate is not None:
            rates[name] = breakdown.pass_rate
    return rates
