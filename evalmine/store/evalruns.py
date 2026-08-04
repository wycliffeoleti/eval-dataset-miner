"""The eval run repository contract, and the serialisation both stores share.

Fourth instance of the pattern. The one addition here is `previous_run`: the
regression detector's default baseline is *the same target's* previous run, so
finding it is a store concern rather than something every caller reimplements.
"""

from __future__ import annotations

from typing import Any, Protocol, Sequence

from evalmine.classify.models import Difficulty
from evalmine.core.models import require_aware_utc
from evalmine.evaluate.models import (
    Dimension,
    DimensionScore,
    EvalResult,
    EvalRun,
    Verdict,
)


class EvalRunNotFound(Exception):
    def __init__(self, run_id: str) -> None:
        super().__init__(f"no eval run named {run_id!r}")
        self.run_id = run_id


class EvalRunRepository(Protocol):
    def start_run(self, run: EvalRun) -> None:
        ...

    def get_run(self, run_id: str) -> EvalRun | None:
        ...

    def latest_run(self, *, target: str | None = None) -> EvalRun | None:
        ...

    def previous_run(self, run_id: str) -> EvalRun | None:
        """The run before this one *for the same target*.

        Same-target on purpose: comparing model A's run against model B's would
        report every difference as a regression and train everyone to ignore the
        report.
        """
        ...

    def save_results(self, results: Sequence[EvalResult]) -> int:
        ...

    def results(self, run_id: str, *, verdict: Verdict | None = None) -> list[EvalResult]:
        ...

    def runs(self, *, limit: int | None = None) -> list[EvalRun]:
        ...


def result_to_row(result: EvalResult) -> dict[str, Any]:
    return {
        "run_id": result.run_id,
        "case_id": result.case_id,
        "verdict": result.verdict.value,
        "response": result.response,
        "latency_ms": result.latency_ms,
        "dimensions": [
            {
                "dimension": score.dimension.value,
                "passed": score.passed,
                "score": score.score,
                "detail": score.detail,
            }
            for score in result.dimensions
        ],
        "failure_detail": result.failure_detail,
        "difficulty": result.difficulty.value,
        "cluster_id": result.cluster_id,
    }


def result_from_row(row: dict[str, Any]) -> EvalResult:
    return EvalResult(
        run_id=row["run_id"],
        case_id=row["case_id"],
        verdict=Verdict(row["verdict"]),
        response=row["response"],
        latency_ms=row["latency_ms"],
        dimensions=tuple(
            DimensionScore(
                dimension=Dimension(item["dimension"]),
                passed=item.get("passed"),
                score=item.get("score"),
                detail=item.get("detail", ""),
            )
            for item in row["dimensions"] or ()
        ),
        failure_detail=row.get("failure_detail", ""),
        difficulty=Difficulty(row["difficulty"]),
        cluster_id=row["cluster_id"],
    )


def run_to_row(run: EvalRun) -> dict[str, Any]:
    return {
        "run_id": run.run_id,
        "created_at": require_aware_utc(run.created_at, "created_at"),
        "target": run.target,
        "judge": run.judge,
        "dataset_size": run.dataset_size,
        "scorer_version": run.scorer_version,
    }


def run_from_row(row: dict[str, Any]) -> EvalRun:
    return EvalRun(**row)
