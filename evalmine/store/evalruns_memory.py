"""In-memory eval run repository."""

from __future__ import annotations

from typing import Any, Sequence

from evalmine.evaluate.models import EvalResult, EvalRun, Verdict
from evalmine.store.evalruns import (
    EvalRunNotFound,
    result_from_row,
    result_to_row,
    run_from_row,
    run_to_row,
)


class MemoryEvalRunRepository:
    def __init__(self) -> None:
        self._runs: dict[str, dict[str, Any]] = {}
        self._results: dict[tuple[str, str], dict[str, Any]] = {}

    def start_run(self, run: EvalRun) -> None:
        self._runs[run.run_id] = run_to_row(run)

    def get_run(self, run_id: str) -> EvalRun | None:
        row = self._runs.get(run_id)
        return run_from_row(dict(row)) if row else None

    def latest_run(self, *, target: str | None = None) -> EvalRun | None:
        candidates = [
            row for row in self._runs.values() if target is None or row["target"] == target
        ]
        if not candidates:
            return None
        # Ties broken by run_id so two runs created in the same millisecond
        # cannot return different answers on different calls.
        newest = max(candidates, key=lambda row: (row["created_at"], row["run_id"]))
        return run_from_row(dict(newest))

    def previous_run(self, run_id: str) -> EvalRun | None:
        current = self._runs.get(run_id)
        if current is None:
            raise EvalRunNotFound(run_id)
        earlier = [
            row
            for row in self._runs.values()
            if row["target"] == current["target"]
            and (row["created_at"], row["run_id"]) < (current["created_at"], current["run_id"])
        ]
        if not earlier:
            return None
        return run_from_row(
            dict(max(earlier, key=lambda row: (row["created_at"], row["run_id"])))
        )

    def save_results(self, results: Sequence[EvalResult]) -> int:
        for result in results:
            if result.run_id not in self._runs:
                raise EvalRunNotFound(result.run_id)
        for result in results:
            self._results[(result.run_id, result.case_id)] = result_to_row(result)
        return len(results)

    def results(self, run_id: str, *, verdict: Verdict | None = None) -> list[EvalResult]:
        rows = [
            row
            for (stored_run, _), row in self._results.items()
            if stored_run == run_id and (verdict is None or row["verdict"] == verdict.value)
        ]
        rows.sort(key=lambda row: row["case_id"])
        return [result_from_row(row) for row in rows]

    def runs(self, *, limit: int | None = None) -> list[EvalRun]:
        rows = sorted(
            self._runs.values(),
            key=lambda row: (row["created_at"], row["run_id"]),
            reverse=True,
        )
        if limit is not None:
            rows = rows[:limit]
        return [run_from_row(dict(row)) for row in rows]
