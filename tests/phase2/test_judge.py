"""The judge: protocol, deterministic fixture, and parsing of real model output."""

import pytest

from evalmine.classify.models import Polarity, QualityVerdict
from evalmine.core.models import CallStatus, FeedbackSignal, Thumbs
from evalmine.judge.base import Judge, JudgeFailure, cache_key
from evalmine.judge.fixture import FixtureJudge
from evalmine.judge.ollama import OllamaJudge, parse_verdict
from evalmine.ollama import OllamaClient

from .conftest import make_log


class TestCacheKey:
    def test_all_three_parts_matter(self):
        base = cache_key("log", "judge", "v1")
        assert base != cache_key("other", "judge", "v1")
        assert base != cache_key("log", "other", "v1")
        # The prompt is the instrument: rewording it moves the scores, so a
        # verdict from the old wording must not be served for the new one.
        assert base != cache_key("log", "judge", "v2")

    def test_it_is_stable(self):
        assert cache_key("log", "judge", "v1") == cache_key("log", "judge", "v1")


class TestFixtureJudge:
    @pytest.fixture
    def judge(self) -> FixtureJudge:
        return FixtureJudge()

    def test_it_satisfies_the_protocol(self, judge):
        assert isinstance(judge, Judge)

    def test_it_is_deterministic(self, judge):
        assert judge.assess(make_log(7)) == judge.assess(make_log(7))

    def test_a_failed_call_scores_the_floor(self, judge):
        verdict = judge.assess(make_log(status=CallStatus.TIMEOUT, response_text=""))
        assert isinstance(verdict, QualityVerdict)
        assert verdict.score == 1
        assert verdict.polarity is Polarity.NEGATIVE

    def test_a_disliked_response_is_negative(self, judge):
        verdict = judge.assess(make_log(feedback=FeedbackSignal(thumbs=Thumbs.DOWN)))
        assert verdict.polarity is Polarity.NEGATIVE

    def test_a_liked_response_is_positive(self, judge):
        verdict = judge.assess(make_log(feedback=FeedbackSignal(thumbs=Thumbs.UP)))
        assert verdict.polarity is Polarity.POSITIVE

    def test_it_never_returns_a_failure(self, judge):
        # The fixture is the default in every test and in the CLI's offline
        # mode. If it could fail, every consumer would need a branch that the
        # fixture path can never exercise.
        logs = [
            make_log(1),
            make_log(2, status=CallStatus.ERROR, response_text=""),
            make_log(3, response_text="x" * 10000),
        ]
        assert all(isinstance(judge.assess(log), QualityVerdict) for log in logs)

    def test_it_produces_a_spread_of_scores(self, judge):
        # Tests that assert on distributions need one to exist. A fixture that
        # returned a constant would make every such assertion vacuous.
        scores = {judge.assess(make_log(index)).score for index in range(60)}
        assert len(scores) >= 3

    def test_every_verdict_names_its_judge_and_prompt(self, judge):
        verdict = judge.assess(make_log())
        assert verdict.judge_id == "fixture"
        assert verdict.prompt_version


class TestVerdictParsing:
    """Small models return well-formed judgements wearing the wrong clothes."""

    def test_clean_json(self):
        parsed = parse_verdict('{"helpful": 4, "accurate": 5, "complete": 3, "score": 4, "reason": "good"}')
        assert parsed == {
            "score": 4, "helpful": 4, "accurate": 5, "complete": 3, "rationale": "good"
        }

    def test_json_fenced_in_a_markdown_block(self):
        # gemma4 does exactly this. Rejecting it would throw away work already
        # paid for.
        parsed = parse_verdict('```json\n{"score": 3, "reason": "ok"}\n```')
        assert parsed is not None and parsed["score"] == 3

    def test_json_preceded_by_prose(self):
        parsed = parse_verdict('Here is my assessment:\n{"score": 5, "reason": "excellent"}')
        assert parsed is not None and parsed["score"] == 5

    def test_floats_are_rounded(self):
        parsed = parse_verdict('{"score": 4.0, "helpful": 3.6, "reason": "r"}')
        assert parsed is not None
        assert parsed["score"] == 4 and parsed["helpful"] == 4

    def test_numeric_strings_are_accepted(self):
        parsed = parse_verdict('{"score": "4", "reason": "r"}')
        assert parsed is not None and parsed["score"] == 4

    def test_missing_dimensions_fall_back_to_the_overall_score(self):
        parsed = parse_verdict('{"score": 2, "reason": "r"}')
        assert parsed == {
            "score": 2, "helpful": 2, "accurate": 2, "complete": 2, "rationale": "r"
        }

    def test_rationale_key_is_accepted_as_well_as_reason(self):
        parsed = parse_verdict('{"score": 3, "rationale": "because"}')
        assert parsed is not None and parsed["rationale"] == "because"

    def test_a_missing_reason_gets_a_placeholder(self):
        parsed = parse_verdict('{"score": 3}')
        assert parsed is not None and parsed["rationale"] == "no reason given"

    @pytest.mark.parametrize("raw", [
        "I cannot rate this.",
        "",
        "{not json at all",
        '{"reason": "no score here"}',
        '["a", "list"]',
    ])
    def test_unusable_output_is_rejected(self, raw):
        assert parse_verdict(raw) is None

    @pytest.mark.parametrize("value", [0, 6, 8, -1, 99])
    def test_an_out_of_range_score_is_rejected_not_clamped(self, value):
        # A model answering 8 has misunderstood the scale. Folding that to 5
        # would record a confident judgement it never made.
        assert parse_verdict('{"score": %d, "reason": "r"}' % value) is None

    def test_a_boolean_is_not_a_score(self):
        assert parse_verdict('{"score": true, "reason": "r"}') is None


class TestOllamaJudgeOffline:
    def test_it_satisfies_the_protocol(self):
        assert isinstance(OllamaJudge(), Judge)

    def test_constructing_one_does_not_require_the_service(self):
        OllamaJudge(client=OllamaClient(host="http://127.0.0.1:1"))

    def test_an_unreachable_service_is_a_failure_not_an_exception(self):
        # One unreachable moment in a batch of several hundred must not discard
        # the records already judged.
        judge = OllamaJudge(client=OllamaClient(host="http://127.0.0.1:1", attempts=1))
        result = judge.assess(make_log())
        assert isinstance(result, JudgeFailure)
        assert result.log_id == make_log().log_id

    def test_an_empty_response_is_scored_without_calling_the_model(self):
        # Nothing to grade, and asking would waste five seconds to be told so.
        judge = OllamaJudge(client=OllamaClient(host="http://127.0.0.1:1", attempts=1))
        verdict = judge.assess(make_log(status=CallStatus.TIMEOUT, response_text=""))
        assert isinstance(verdict, QualityVerdict) and verdict.score == 1

    def test_a_failure_does_not_echo_model_output(self):
        judge = OllamaJudge(client=OllamaClient(host="http://127.0.0.1:1", attempts=1))
        result = judge.assess(make_log(user_prompt="my secret is hunter2 hunter2"))
        assert isinstance(result, JudgeFailure)
        assert "hunter2" not in result.reason

    def test_the_judge_id_names_the_model(self):
        assert OllamaJudge(model="some-model").judge_id == "ollama/some-model"
