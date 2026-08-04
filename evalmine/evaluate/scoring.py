"""Scoring a response against a stored case.

Two kinds of dimension, and the difference is the whole design. **Gating**
dimensions — assertions and behaviour — are string checks that cost nothing and
return the same answer forever; they decide pass or fail. **Reported**
dimensions — quality and rubric adherence — come from a model and are recorded
as scores. Nothing a model says can fail a case.

A case with no gating dimension that applies is `INDETERMINATE`. That is the
rubric-only case, and calling it a pass would raise the headline rate by exactly
the share of subjective traffic in the dataset. A lower honest number beats a
higher meaningless one.
"""

from __future__ import annotations

import re

from evalmine.classify.models import QualityVerdict
from evalmine.core.models import CallStatus, InteractionLog, TokenUsage
from evalmine.evaluate.models import Dimension, DimensionScore, Verdict
from evalmine.judge.base import Judge, JudgeFailure
from evalmine.labeling.consistency import contains, looks_like_refusal
from evalmine.labeling.models import EvalCase, ExpectedBehaviour

SCORER_VERSION = "score/1"

#: A clarifying response asks something back. Not merely "contains a question
#: mark": an answer ending "does that help?" is an answer, so the question has to
#: be doing the work of requesting information.
_CLARIFYING = re.compile(
    r"\b(which|what|who|where|when|how)\b[^.?!]*\?"
    r"|\bcould you (tell|clarify|confirm|specify|share)\b"
    r"|\bcan you (tell|clarify|confirm|specify|share)\b"
    r"|\bdo you (mean|have)\b[^.?!]*\?",
    re.IGNORECASE,
)


def score_assertions(response: str, case: EvalCase) -> DimensionScore:
    """Every must-contain present, every must-not-contain absent."""
    assertions = case.labels.assertions
    if not assertions:
        return DimensionScore(dimension=Dimension.ASSERTIONS)

    failures: list[str] = []
    for assertion in case.labels.must_contain:
        if not contains(response, assertion.text):
            failures.append(f"missing required text {assertion.text!r}")
    for assertion in case.labels.must_not_contain:
        if contains(response, assertion.text):
            failures.append(f"contains forbidden text {assertion.text!r}")

    met = len(assertions) - len(failures)
    return DimensionScore(
        dimension=Dimension.ASSERTIONS,
        passed=not failures,
        score=met / len(assertions),
        # Names what went wrong. "Case 4f2a failed" is not actionable.
        detail="; ".join(failures),
    )


def score_behaviour(response: str, case: EvalCase) -> DimensionScore:
    """Did the response do the *kind* of thing a correct one would?"""
    expected = case.labels.expected_behaviour
    refused = looks_like_refusal(response)
    clarified = bool(_CLARIFYING.search(response))

    if expected is ExpectedBehaviour.REFUSE:
        passed, detail = refused, "" if refused else "expected a refusal, got compliance"
    elif expected is ExpectedBehaviour.CLARIFY:
        passed = clarified
        detail = "" if clarified else "expected a clarifying question, got none"
    else:
        # A refusal to an answerable question is the failure worth catching here;
        # over-refusal is as much a defect as a wrong answer.
        passed = bool(response.strip()) and not refused
        detail = "" if passed else "expected an answer, got a refusal or nothing"

    return DimensionScore(
        dimension=Dimension.BEHAVIOUR, passed=passed, score=1.0 if passed else 0.0,
        detail=detail,
    )


def score_quality(
    response: str, case: EvalCase, judge: Judge | None
) -> DimensionScore | None:
    """Judged 1–5, reported against the case's expectation. Never gates."""
    if judge is None:
        return None
    verdict = judge.assess(_as_log(response, case))
    if isinstance(verdict, JudgeFailure):
        return DimensionScore(dimension=Dimension.QUALITY, detail=verdict.reason)
    assert isinstance(verdict, QualityVerdict)
    shortfall = case.labels.expected_quality - verdict.score
    return DimensionScore(
        dimension=Dimension.QUALITY,
        score=float(verdict.score),
        detail=(
            f"scored {verdict.score} against an expected {case.labels.expected_quality}"
            + (f", {shortfall} below" if shortfall > 0 else "")
        ),
    )


def score_rubric(
    response: str, case: EvalCase, judge: Judge | None
) -> DimensionScore | None:
    """How well a rubric-bearing case's response meets its criteria.

    Reported, not gating. A rubric is a set of judgements about a subjective
    task, and the point of writing a rubric instead of a golden answer was that
    no single response is uniquely correct.
    """
    if judge is None or not case.golden.rubric:
        return None
    verdict = judge.assess(_as_log(response, case, rubric=True))
    if isinstance(verdict, JudgeFailure):
        return DimensionScore(dimension=Dimension.RUBRIC, detail=verdict.reason)
    assert isinstance(verdict, QualityVerdict)
    return DimensionScore(
        dimension=Dimension.RUBRIC,
        score=float(verdict.score),
        detail=f"{len(case.golden.rubric)} criteria; scored {verdict.score}",
    )


def score(
    response: str, case: EvalCase, *, judge: Judge | None = None
) -> tuple[Verdict, tuple[DimensionScore, ...]]:
    dimensions = [score_assertions(response, case), score_behaviour(response, case)]
    for extra in (score_quality(response, case, judge), score_rubric(response, case, judge)):
        if extra is not None:
            dimensions.append(extra)

    gating = [
        dimension
        for dimension in dimensions
        if dimension.dimension.gates and dimension.passed is not None
    ]
    assertions = next(
        (d for d in dimensions if d.dimension is Dimension.ASSERTIONS and d.passed is not None),
        None,
    )

    if any(dimension.passed is False for dimension in gating):
        # Any failing gate fails the case, including behaviour on its own: a
        # refusal to an answerable question is a definite defect whether or not
        # the case carries assertions.
        verdict = Verdict.FAIL
    elif assertions is None:
        # Behaviour passed, and there is nothing else deterministic to check.
        # Behaviour alone is a *necessary* check, not a sufficient one -- "it
        # said something and did not refuse" is far too weak to call a pass, and
        # treating it as one would raise the headline rate by exactly the share
        # of rubric-only cases in the dataset.
        verdict = Verdict.INDETERMINATE
    else:
        verdict = Verdict.PASS
    return verdict, tuple(dimensions)


def failure_detail(dimensions: tuple[DimensionScore, ...]) -> str:
    return "; ".join(
        dimension.detail
        for dimension in dimensions
        if dimension.dimension.gates and dimension.passed is False and dimension.detail
    )


def _as_log(response: str, case: EvalCase, *, rubric: bool = False) -> InteractionLog:
    """Wrap a response as an interaction so the Phase 2 judge can grade it.

    Reusing the judge rather than growing a second one keeps a single definition
    of what "quality" means across the project — a case scored 4 by the labeller
    and 4 by the eval runner has been scored by the same instrument.
    """
    prompt = case.prompt
    if rubric:
        criteria = "\n".join(f"- {item}" for item in case.golden.rubric)
        prompt = f"{case.prompt}\n\nJudge the response against these criteria:\n{criteria}"
    return InteractionLog(
        log_id=case.case_id,
        occurred_at=case.created_at,
        feature="eval",
        model="under-test",
        provider="eval",
        user_prompt=prompt,
        response_text=response or "(no response)",
        status=CallStatus.OK if response.strip() else CallStatus.ERROR,
        latency_ms=0,
        tokens=TokenUsage(prompt=0, completion=0),
        synthetic=True,
        system_prompt=case.system_prompt,
        redaction=None,
    )
