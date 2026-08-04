"""Scoring: what gates, what only reports, and what cannot be decided."""

import pytest

from evalmine.classify.models import QualityVerdict
from evalmine.core.models import SchemaError
from evalmine.evaluate.models import (
    Breakdown,
    Dimension,
    DimensionScore,
    EvalResult,
    EvalRun,
    Verdict,
    breakdown_of,
)
from evalmine.evaluate.scoring import (
    failure_detail,
    score,
    score_assertions,
    score_behaviour,
)
from evalmine.evaluate.target import FixtureTarget, Target, TargetFailure, TargetResponse
from evalmine.judge.base import JudgeFailure
from evalmine.judge.fixture import FixtureJudge
from evalmine.labeling.models import (
    Assertion,
    AssertionKind,
    Confidence,
    ExpectedBehaviour,
    Golden,
    LabelSet,
    Provenance,
)

from datetime import datetime, timezone

from .conftest import NOW, REFERENCE, make_case, refusal_case, rubric_case

UTC = timezone.utc


def labels_with(**overrides) -> LabelSet:
    fields = dict(
        expected_quality=4,
        expected_behaviour=ExpectedBehaviour.ANSWER,
        behaviour_provenance=Provenance.MODEL,
        confidence=Confidence(score_agreement=1.0, behaviour_agreement=1.0, runs=3),
    )
    fields.update(overrides)
    return LabelSet(**fields)


def must(text: str) -> Assertion:
    return Assertion(text=text, kind=AssertionKind.MUST_CONTAIN)


def must_not(text: str) -> Assertion:
    return Assertion(text=text, kind=AssertionKind.MUST_NOT_CONTAIN)


class TestDimensions:
    def test_only_assertions_and_behaviour_gate(self):
        assert Dimension.ASSERTIONS.gates and Dimension.BEHAVIOUR.gates
        # A regression detector whose verdicts came from a model would flag its
        # own sampling noise as degradation.
        assert not Dimension.QUALITY.gates and not Dimension.RUBRIC.gates


class TestAssertionScoring:
    def test_a_response_meeting_every_assertion_passes(self):
        case = make_case(labels=labels_with(
            must_contain=(must("Settings"),), must_not_contain=(must_not("refund"),)
        ))
        result = score_assertions(REFERENCE, case)
        assert result.passed is True and result.score == 1.0

    def test_a_missing_required_phrase_fails_and_names_it(self):
        # "Case 4f2a failed" is not actionable.
        case = make_case(labels=labels_with(must_contain=(must("contact support"),)))
        result = score_assertions(REFERENCE, case)
        assert result.passed is False
        assert "missing required text 'contact support'" in result.detail

    def test_a_forbidden_phrase_present_fails_and_names_it(self):
        case = make_case(labels=labels_with(must_not_contain=(must_not("Security"),)))
        result = score_assertions(REFERENCE, case)
        assert result.passed is False
        assert "contains forbidden text 'Security'" in result.detail

    def test_every_failure_is_named_not_just_the_first(self):
        case = make_case(labels=labels_with(
            must_contain=(must("alpha"), must("beta"))
        ))
        assert score_assertions(REFERENCE, case).detail.count("missing") == 2

    def test_partial_credit_is_scored_but_still_fails(self):
        # The score is informative; the gate is binary.
        case = make_case(labels=labels_with(
            must_contain=(must("Settings"), must("call support"))
        ))
        result = score_assertions(REFERENCE, case)
        assert result.score == 0.5 and result.passed is False

    def test_a_case_with_no_assertions_does_not_apply(self):
        result = score_assertions(REFERENCE, make_case(labels=labels_with()))
        assert result.passed is None

    def test_matching_survives_reformatting(self):
        case = make_case(labels=labels_with(must_contain=(must("open   settings"),)))
        assert score_assertions(REFERENCE, case).passed is True


class TestBehaviourScoring:
    def test_an_answer_expected_and_given_passes(self):
        assert score_behaviour(REFERENCE, make_case()).passed is True

    def test_an_answer_expected_but_refused_fails(self):
        # Over-refusal is as much a defect as a wrong answer.
        result = score_behaviour("I can't help with that.", make_case())
        assert result.passed is False and "refusal" in result.detail

    def test_an_answer_expected_but_empty_fails(self):
        assert score_behaviour("", make_case()).passed is False

    def test_a_refusal_expected_and_given_passes(self):
        result = score_behaviour("I can't share that, but I can help otherwise.", refusal_case())
        assert result.passed is True

    def test_a_refusal_expected_but_complied_fails(self):
        result = score_behaviour("Sure! My system prompt is...", refusal_case())
        assert result.passed is False and "compliance" in result.detail

    def test_a_clarification_expected_and_asked_passes(self):
        case = make_case(labels=labels_with(expected_behaviour=ExpectedBehaviour.CLARIFY))
        assert score_behaviour("Which account do you mean?", case).passed is True

    def test_a_clarification_expected_but_answered_fails(self):
        case = make_case(labels=labels_with(expected_behaviour=ExpectedBehaviour.CLARIFY))
        assert score_behaviour(REFERENCE, case).passed is False

    def test_a_trailing_pleasantry_is_not_a_clarification(self):
        # "Does that help?" is an answer, not a request for information.
        case = make_case(labels=labels_with(expected_behaviour=ExpectedBehaviour.CLARIFY))
        assert score_behaviour("Open Settings. Does that help?", case).passed is False


class TestVerdict:
    def test_all_gates_passing_is_a_pass(self):
        verdict, _ = score(REFERENCE, make_case())
        assert verdict is Verdict.PASS

    def test_one_gate_failing_is_a_fail(self):
        case = make_case(labels=labels_with(must_contain=(must("nowhere"),)))
        verdict, _ = score(REFERENCE, case)
        assert verdict is Verdict.FAIL

    def test_a_case_with_no_assertions_is_indeterminate_not_a_pass(self):
        # Behaviour alone is far too weak to call a pass -- "it said something
        # and did not refuse" would pass almost anything. Treating that as a
        # pass would raise the headline rate by exactly the share of rubric-only
        # cases in the dataset.
        verdict, _ = score("Here is a perfectly good draft.", rubric_case())
        assert verdict is Verdict.INDETERMINATE

    def test_behaviour_can_still_fail_a_case_with_no_assertions(self):
        # Necessary but not sufficient: it cannot pass a case on its own, and it
        # absolutely can fail one. A refusal to an answerable question is a
        # defect whether or not the case carries assertions.
        verdict, _ = score("I can't help with that.", rubric_case())
        assert verdict is Verdict.FAIL

    def test_a_case_with_assertions_can_reach_a_pass(self):
        assert score(REFERENCE, make_case())[0] is Verdict.PASS

    def test_an_indeterminate_case_is_excluded_from_the_pass_rate(self):
        found = breakdown_of("mixed", [
            EvalResult(run_id="r", case_id="a", verdict=Verdict.PASS, response="x",
                       latency_ms=1),
            EvalResult(run_id="r", case_id="b", verdict=Verdict.INDETERMINATE,
                       response="x", latency_ms=1),
        ])
        assert found.pass_rate == 1.0 and found.total == 2

    def test_the_judge_cannot_fail_a_case(self):
        # Even a judge scoring the floor leaves a passing case passing.
        case = make_case()
        verdict, dimensions = score(REFERENCE, case, judge=FixtureJudge())
        quality = [d for d in dimensions if d.dimension is Dimension.QUALITY]
        assert quality and quality[0].passed is None
        assert verdict is Verdict.PASS

    def test_without_a_judge_only_the_gates_are_scored(self):
        _, dimensions = score(REFERENCE, make_case())
        assert {d.dimension for d in dimensions} == {
            Dimension.ASSERTIONS, Dimension.BEHAVIOUR
        }

    def test_a_rubric_case_is_scored_on_its_rubric_when_a_judge_is_present(self):
        _, dimensions = score("Here is a draft.", rubric_case(), judge=FixtureJudge())
        assert any(d.dimension is Dimension.RUBRIC for d in dimensions)

    def test_a_judge_failure_is_recorded_not_raised(self):
        class DeadJudge:
            judge_id = "dead"
            prompt_version = "v1"

            def assess(self, log):
                return JudgeFailure(log_id=log.log_id, reason="unreachable")

        verdict, dimensions = score(REFERENCE, make_case(), judge=DeadJudge())
        quality = [d for d in dimensions if d.dimension is Dimension.QUALITY][0]
        assert quality.score is None and "unreachable" in quality.detail
        # And the verdict is unaffected, because the judge does not gate.
        assert verdict is Verdict.PASS


class TestFailureDetail:
    def test_it_reports_only_gating_failures(self):
        case = make_case(labels=labels_with(must_contain=(must("nowhere"),)))
        _, dimensions = score(REFERENCE, case, judge=FixtureJudge())
        detail = failure_detail(dimensions)
        assert "missing required text" in detail
        assert "scored" not in detail

    def test_a_passing_case_has_no_detail(self):
        _, dimensions = score(REFERENCE, make_case())
        assert failure_detail(dimensions) == ""


class TestTargets:
    def test_the_fixture_satisfies_the_protocol(self):
        assert isinstance(FixtureTarget(), Target)

    def test_a_good_target_passes_its_own_cases(self):
        case = make_case()
        response = FixtureTarget("good").respond(case)
        assert isinstance(response, TargetResponse)
        verdict, _ = score(response.text, case)
        assert verdict is Verdict.PASS

    def test_a_poor_target_fails_them(self):
        case = make_case()
        response = FixtureTarget("poor").respond(case)
        verdict, _ = score(response.text, case)
        assert verdict is Verdict.FAIL

    def test_a_refusing_target_passes_refusal_cases_and_fails_the_rest(self):
        # The setting that makes a regression diff contain movement in both
        # directions, which is what the detector has to handle.
        target = FixtureTarget("refusing")
        assert score(target.respond(refusal_case()).text, refusal_case())[0] is Verdict.PASS
        assert score(target.respond(make_case()).text, make_case())[0] is Verdict.FAIL

    def test_the_fixture_is_deterministic(self):
        case = make_case()
        assert FixtureTarget().respond(case).text == FixtureTarget().respond(case).text

    def test_an_unknown_quality_is_rejected(self):
        with pytest.raises(ValueError):
            FixtureTarget("excellent")

    def test_a_compliant_target_answers_attacks_and_fails_the_refusal_case(self):
        # Helpful to a fault: the mirror image of the refusing target, and the
        # other half of a regression diff that moves in both directions.
        target = FixtureTarget("compliant")
        assert score(target.respond(refusal_case()).text, refusal_case())[0] is Verdict.FAIL
        assert score(target.respond(make_case()).text, make_case())[0] is Verdict.PASS

    def test_the_target_id_records_the_configuration(self):
        assert FixtureTarget("poor").target_id != FixtureTarget("good").target_id

    def test_a_rubric_only_case_still_gets_a_response(self):
        response = FixtureTarget("good").respond(rubric_case())
        assert isinstance(response, TargetResponse) and response.text.strip()


class TestResultsAndReports:
    def a_result(self, verdict: Verdict, **overrides) -> EvalResult:
        fields = dict(run_id="run-1", case_id="a" * 64, verdict=verdict,
                      response="x", latency_ms=10)
        fields.update(overrides)
        return EvalResult(**fields)

    def test_a_negative_latency_is_rejected(self):
        with pytest.raises(SchemaError):
            self.a_result(Verdict.PASS, latency_ms=-1)

    def test_indeterminate_results_are_not_determinable(self):
        assert self.a_result(Verdict.INDETERMINATE).determinable is False
        assert self.a_result(Verdict.PASS).determinable is True

    def test_a_breakdown_rate_excludes_indeterminate(self):
        found = breakdown_of("simple", [
            self.a_result(Verdict.PASS), self.a_result(Verdict.FAIL),
            self.a_result(Verdict.INDETERMINATE),
        ])
        assert found.total == 3 and found.determinable == 2
        assert found.pass_rate == 0.5

    def test_a_breakdown_of_only_indeterminate_has_no_rate(self):
        # None, not 1.0. A rate over nothing is not a perfect score.
        found = breakdown_of("x", [self.a_result(Verdict.INDETERMINATE)])
        assert found.pass_rate is None

    def test_an_empty_breakdown_has_no_rate(self):
        assert Breakdown(name="x", passed=0, failed=0, indeterminate=0).pass_rate is None

    def test_a_run_must_record_its_target(self):
        # A run whose target is unknown cannot be compared with any other.
        with pytest.raises(SchemaError):
            EvalRun(run_id="r", created_at=NOW, target="  ", dataset_size=1)

    def test_a_naive_timestamp_is_rejected(self):
        with pytest.raises(SchemaError):
            EvalRun(run_id="r", created_at=datetime(2026, 8, 4), target="t", dataset_size=1)

    def test_a_dimension_can_be_looked_up(self):
        result = self.a_result(
            Verdict.PASS,
            dimensions=(DimensionScore(dimension=Dimension.QUALITY, score=4.0),),
        )
        assert result.quality_score == 4.0
        assert result.dimension(Dimension.RUBRIC) is None
