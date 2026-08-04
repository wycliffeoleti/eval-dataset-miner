"""The vocabulary of an eval run.

The distinction that shapes everything here is between dimensions that **gate**
and dimensions that **report**. Assertions and behaviour are string checks: free,
deterministic, and identical forever. Quality and rubric adherence come from a
model. Only the first kind decides pass or fail.

A regression detector whose verdicts came from a 4B judge would flag its own
sampling noise as model degradation, and would be switched off within a week of
anyone relying on it. So the judge scores, and the string checks decide.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from evalmine.classify.models import Difficulty
from evalmine.core.models import SchemaError, require_aware_utc


class Verdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    #: Nothing deterministic to check — a rubric-only case with no assertions.
    #: Deliberately not a pass: treating these as passing would inflate the
    #: headline rate by exactly the share of subjective traffic in the dataset.
    INDETERMINATE = "indeterminate"


class Dimension(str, Enum):
    ASSERTIONS = "assertions"
    BEHAVIOUR = "behaviour"
    QUALITY = "quality"
    RUBRIC = "rubric"

    @property
    def gates(self) -> bool:
        return self in (Dimension.ASSERTIONS, Dimension.BEHAVIOUR)


@dataclass(frozen=True, slots=True)
class DimensionScore:
    """One dimension's outcome.

    ``passed`` is ``None`` when the dimension does not apply — a case with no
    assertions has nothing for the assertion gate to say. ``detail`` names *what*
    went wrong: "case 4f2a failed" is not actionable, "missing required text
    'contact support'" is.
    """

    dimension: Dimension
    passed: bool | None = None
    score: float | None = None
    detail: str = ""

    @property
    def applies(self) -> bool:
        return self.passed is not None or self.score is not None


@dataclass(frozen=True, slots=True)
class EvalResult:
    run_id: str
    case_id: str
    verdict: Verdict
    response: str
    latency_ms: int
    dimensions: tuple[DimensionScore, ...] = ()
    #: Denormalised from the case so a report can group without a join.
    difficulty: Difficulty = Difficulty.SIMPLE
    cluster_id: int = -1
    failure_detail: str = ""

    def __post_init__(self) -> None:
        if not self.run_id.strip() or not self.case_id.strip():
            raise SchemaError("run_id and case_id must not be blank")
        if self.latency_ms < 0:
            raise SchemaError("latency_ms must not be negative")

    @property
    def determinable(self) -> bool:
        return self.verdict is not Verdict.INDETERMINATE

    @property
    def passed(self) -> bool:
        return self.verdict is Verdict.PASS

    def dimension(self, dimension: Dimension) -> DimensionScore | None:
        for score in self.dimensions:
            if score.dimension is dimension:
                return score
        return None

    @property
    def quality_score(self) -> float | None:
        found = self.dimension(Dimension.QUALITY)
        return found.score if found else None


@dataclass(frozen=True, slots=True)
class EvalRun:
    run_id: str
    created_at: datetime
    target: str
    dataset_size: int
    judge: str = ""
    scorer_version: str = "score/1"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "created_at", require_aware_utc(self.created_at, "created_at")
        )
        if not self.run_id.strip():
            raise SchemaError("run_id must not be blank")
        if not self.target.strip():
            # A run whose target is unrecorded cannot be compared with any other
            # run, which is the only thing an eval run is for.
            raise SchemaError("an eval run must record its target")
        if self.dataset_size < 0:
            raise SchemaError("dataset_size must not be negative")


@dataclass(frozen=True, slots=True)
class Breakdown:
    """Pass rate for one slice, over determinable cases only."""

    name: str
    passed: int
    failed: int
    indeterminate: int

    @property
    def determinable(self) -> int:
        return self.passed + self.failed

    @property
    def total(self) -> int:
        return self.determinable + self.indeterminate

    @property
    def pass_rate(self) -> float | None:
        return self.passed / self.determinable if self.determinable else None


@dataclass(frozen=True, slots=True)
class EvalReport:
    run: EvalRun
    passed: int
    failed: int
    indeterminate: int
    by_difficulty: tuple[Breakdown, ...] = ()
    by_cluster: tuple[Breakdown, ...] = ()
    by_dimension: tuple[Breakdown, ...] = ()
    mean_quality: float | None = None
    target_failures: int = 0

    @property
    def total(self) -> int:
        return self.passed + self.failed + self.indeterminate

    @property
    def determinable(self) -> int:
        return self.passed + self.failed

    @property
    def pass_rate(self) -> float | None:
        """Over determinable cases. ``None`` when nothing could be determined.

        Not over the total, on purpose. Counting indeterminate cases as passes
        would make the number go up as the dataset gets *less* checkable.
        """
        return self.passed / self.determinable if self.determinable else None


def breakdown_of(name: str, results: list[EvalResult]) -> Breakdown:
    return Breakdown(
        name=name,
        passed=sum(1 for result in results if result.verdict is Verdict.PASS),
        failed=sum(1 for result in results if result.verdict is Verdict.FAIL),
        indeterminate=sum(
            1 for result in results if result.verdict is Verdict.INDETERMINATE
        ),
    )
