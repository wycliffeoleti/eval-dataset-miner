"""Runs the dataset against a target and reports what happened.

Only `accepted` cases are evaluated. A case sitting in the review queue has not
been trusted yet, and letting untrusted cases decide a pass rate would mean the
number moves when a reviewer changes their mind about a label rather than when
the model changes.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Sequence

from evalmine.clock import Clock, SystemClock
from evalmine.evaluate.models import (
    Breakdown,
    Dimension,
    EvalReport,
    EvalResult,
    EvalRun,
    Verdict,
    breakdown_of,
)
from evalmine.evaluate.scoring import SCORER_VERSION, failure_detail, score
from evalmine.evaluate.target import Target, TargetFailure
from evalmine.judge.base import Judge
from evalmine.labeling.models import CaseStatus
from evalmine.store.evalcases import EvalCaseRepository
from evalmine.store.evalruns import EvalRunRepository


@dataclass(frozen=True, slots=True)
class RunOutcome:
    report: EvalReport
    results: tuple[EvalResult, ...]


class EvalRunner:
    def __init__(
        self,
        cases: EvalCaseRepository,
        runs: EvalRunRepository,
        *,
        target: Target,
        judge: Judge | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._cases = cases
        self._runs = runs
        self._target = target
        self._judge = judge
        self._clock = clock or SystemClock()

    def run(self, *, limit: int | None = None, run_id: str | None = None) -> RunOutcome:
        dataset = self._cases.cases(status=CaseStatus.ACCEPTED, limit=limit)
        run = EvalRun(
            run_id=run_id or f"eval-{uuid.uuid4().hex[:12]}",
            created_at=self._clock.now(),
            target=self._target.target_id,
            judge=self._judge.judge_id if self._judge else "",
            dataset_size=len(dataset),
            scorer_version=SCORER_VERSION,
        )
        self._runs.start_run(run)

        results: list[EvalResult] = []
        target_failures = 0
        for case in dataset:
            response = self._target.respond(case)
            if isinstance(response, TargetFailure):
                target_failures += 1
                # A target that could not answer has failed the case. Not
                # indeterminate: indeterminate means "the dataset cannot decide",
                # and here the dataset is fine and the model did not respond.
                results.append(
                    EvalResult(
                        run_id=run.run_id, case_id=case.case_id, verdict=Verdict.FAIL,
                        response="", latency_ms=0, failure_detail=response.reason,
                        difficulty=case.difficulty, cluster_id=case.cluster_id,
                    )
                )
                continue

            verdict, dimensions = score(response.text, case, judge=self._judge)
            results.append(
                EvalResult(
                    run_id=run.run_id,
                    case_id=case.case_id,
                    verdict=verdict,
                    response=response.text,
                    latency_ms=response.latency_ms,
                    dimensions=dimensions,
                    failure_detail=failure_detail(dimensions),
                    difficulty=case.difficulty,
                    cluster_id=case.cluster_id,
                )
            )

        self._runs.save_results(results)
        return RunOutcome(
            report=build_report(run, results, target_failures=target_failures),
            results=tuple(results),
        )


def build_report(
    run: EvalRun, results: Sequence[EvalResult], *, target_failures: int = 0
) -> EvalReport:
    by_difficulty = _group(results, lambda result: result.difficulty.value)
    by_cluster = _group(results, lambda result: str(result.cluster_id))
    qualities = [
        result.quality_score for result in results if result.quality_score is not None
    ]
    return EvalReport(
        run=run,
        passed=sum(1 for result in results if result.verdict is Verdict.PASS),
        failed=sum(1 for result in results if result.verdict is Verdict.FAIL),
        indeterminate=sum(
            1 for result in results if result.verdict is Verdict.INDETERMINATE
        ),
        by_difficulty=by_difficulty,
        by_cluster=by_cluster,
        by_dimension=_by_dimension(results),
        mean_quality=sum(qualities) / len(qualities) if qualities else None,
        target_failures=target_failures,
    )


def _group(results: Sequence[EvalResult], key) -> tuple[Breakdown, ...]:
    grouped: dict[str, list[EvalResult]] = {}
    for result in results:
        grouped.setdefault(key(result), []).append(result)
    rows = [breakdown_of(name, members) for name, members in grouped.items()]
    # Worst pass rate first: the point of a breakdown is finding where it broke.
    # Slices with nothing determinable sort last rather than looking perfect.
    return tuple(
        sorted(rows, key=lambda row: (row.pass_rate is None, row.pass_rate or 0.0, row.name))
    )


def _by_dimension(results: Sequence[EvalResult]) -> tuple[Breakdown, ...]:
    rows = []
    for dimension in Dimension:
        scored = [
            result for result in results if (found := result.dimension(dimension)) and found.applies
        ]
        if not scored:
            continue
        passed = sum(
            1 for result in scored if (found := result.dimension(dimension)) and found.passed
        )
        failed = sum(
            1
            for result in scored
            if (found := result.dimension(dimension)) and found.passed is False
        )
        rows.append(
            Breakdown(
                name=dimension.value,
                passed=passed,
                failed=failed,
                # A judged dimension has no pass/fail; it is present but not
                # determinable, which is exactly what indeterminate means here.
                indeterminate=len(scored) - passed - failed,
            )
        )
    return tuple(rows)
