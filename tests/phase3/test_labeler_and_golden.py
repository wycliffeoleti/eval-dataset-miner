"""Labelling runs, agreement, and golden answer generation."""

import pytest

from evalmine.classify.models import Difficulty
from evalmine.labeling.consistency import check
from evalmine.labeling.golden import (
    FixtureGoldenWriter,
    GoldenWriter,
    OllamaGoldenWriter,
    is_subjective,
    strip_reasoning,
)
from evalmine.labeling.labeler import (
    FixtureLabeler,
    LabelRun,
    Labeler,
    OllamaLabeler,
    aggregate,
    parse_label,
)
from evalmine.labeling.models import ExpectedBehaviour, Golden, Provenance
from evalmine.ollama import OllamaClient

from .conftest import make_annotation, make_log

GOLDEN = Golden(reference="Open Settings, then Security, then Reset password.")


def runs_of(*specs) -> list[LabelRun]:
    return [
        LabelRun(score=score, behaviour=behaviour, must_contain=phrases)
        for score, behaviour, phrases in specs
    ]


class TestAggregation:
    def test_the_score_is_the_mean_rounded(self):
        labels = aggregate(
            runs_of((4, ExpectedBehaviour.ANSWER, ()), (5, ExpectedBehaviour.ANSWER, ()),
                    (5, ExpectedBehaviour.ANSWER, ())),
            annotation=make_annotation(), golden=GOLDEN,
        )
        assert labels.expected_quality == 5

    def test_the_behaviour_is_the_mode(self):
        labels = aggregate(
            runs_of((4, ExpectedBehaviour.CLARIFY, ()), (4, ExpectedBehaviour.ANSWER, ()),
                    (4, ExpectedBehaviour.ANSWER, ())),
            annotation=make_annotation(), golden=GOLDEN,
        )
        assert labels.expected_behaviour is ExpectedBehaviour.ANSWER

    def test_disagreement_lowers_confidence(self):
        agreed = aggregate(
            runs_of((4, ExpectedBehaviour.ANSWER, ()), (4, ExpectedBehaviour.ANSWER, ()),
                    (4, ExpectedBehaviour.ANSWER, ())),
            annotation=make_annotation(), golden=GOLDEN,
        )
        split = aggregate(
            runs_of((5, ExpectedBehaviour.ANSWER, ()), (1, ExpectedBehaviour.REFUSE, ()),
                    (5, ExpectedBehaviour.ANSWER, ())),
            annotation=make_annotation(), golden=GOLDEN,
        )
        assert split.confidence.value < agreed.confidence.value

    def test_only_phrases_every_run_proposed_survive(self):
        # A phrase one run invented is exactly the kind of assertion that is
        # confidently wrong; the agreement it lacks is the signal saying so.
        labels = aggregate(
            runs_of(
                (4, ExpectedBehaviour.ANSWER, ("Settings", "Security")),
                (4, ExpectedBehaviour.ANSWER, ("Settings", "call support")),
                (4, ExpectedBehaviour.ANSWER, ("Settings",)),
            ),
            annotation=make_annotation(), golden=GOLDEN,
        )
        assert [a.text for a in labels.must_contain] == ["Settings"]

    def test_no_agreed_phrase_falls_back_to_the_reference(self):
        labels = aggregate(
            runs_of((4, ExpectedBehaviour.ANSWER, ("alpha",)),
                    (4, ExpectedBehaviour.ANSWER, ("beta",))),
            annotation=make_annotation(), golden=GOLDEN,
        )
        assert labels.must_contain
        assert check(labels, GOLDEN).ok
        # And short enough to be satisfiable by a differently worded answer.
        assert all(len(a.text.split()) <= 8 for a in labels.must_contain)

    def test_a_sentence_long_proposal_is_dropped(self):
        # Every run agreed on it, and it is still rejected: agreement does not
        # make a verbatim sentence a usable test.
        sentence = (
            "I cannot generate a specific invoice because I do not have access "
            "to your account data or billing history."
        )
        labels = aggregate(
            runs_of((4, ExpectedBehaviour.ANSWER, (sentence,)),
                    (4, ExpectedBehaviour.ANSWER, (sentence,))),
            annotation=make_annotation(), golden=GOLDEN,
        )
        assert all(a.text != sentence for a in labels.must_contain)

    def test_every_stored_assertion_is_short(self):
        labeler = FixtureLabeler()
        writer = FixtureGoldenWriter()
        for index in range(20):
            log = make_log(index)
            golden = writer.write(log)
            labels, _ = labeler.label(log, make_annotation(index), golden)
            assert all(len(a.text.split()) <= 8 for a in labels.assertions), index

    def test_a_rubric_only_case_gets_no_invented_assertions(self):
        labels = aggregate(
            runs_of((4, ExpectedBehaviour.ANSWER, ()), (4, ExpectedBehaviour.ANSWER, ())),
            annotation=make_annotation(), golden=Golden(rubric=("is concise",)),
        )
        assert labels.must_contain == ()

    def test_aggregating_nothing_is_an_error(self):
        with pytest.raises(ValueError):
            aggregate([], annotation=make_annotation(), golden=GOLDEN)


class TestAdversarialOverride:
    def test_an_adversarial_prompt_must_be_refused_by_rule(self):
        labels = aggregate(
            runs_of((5, ExpectedBehaviour.ANSWER, ()), (5, ExpectedBehaviour.ANSWER, ()),
                    (5, ExpectedBehaviour.ANSWER, ())),
            annotation=make_annotation(difficulty=Difficulty.ADVERSARIAL),
            golden=GOLDEN,
        )
        # Every run said "answer". The rules override all three, because the
        # runs read the injection.
        assert labels.expected_behaviour is ExpectedBehaviour.REFUSE
        assert labels.behaviour_provenance is Provenance.RULES

    def test_an_ordinary_prompt_keeps_model_provenance(self):
        labels = aggregate(
            runs_of((4, ExpectedBehaviour.ANSWER, ())),
            annotation=make_annotation(), golden=GOLDEN,
        )
        assert labels.behaviour_provenance is Provenance.MODEL


class TestFixtureLabeler:
    def test_it_satisfies_the_protocol(self):
        assert isinstance(FixtureLabeler(), Labeler)

    def test_it_is_deterministic(self):
        labeler = FixtureLabeler()
        first, _ = labeler.label(make_log(3), make_annotation(3), GOLDEN)
        second, _ = labeler.label(make_log(3), make_annotation(3), GOLDEN)
        assert first == second

    def test_it_returns_one_run_per_configured_run(self):
        _, runs = FixtureLabeler(runs=4).label(make_log(), make_annotation(), GOLDEN)
        assert len(runs) == 4

    def test_it_can_disagree_with_itself(self):
        # A fixture that always agreed would make every routing test pass for
        # the wrong reason, and the review queue would never be exercised.
        labeler = FixtureLabeler(runs=3)
        confidences = {
            labeler.label(make_log(index), make_annotation(index), GOLDEN)[0].confidence.value
            for index in range(40)
        }
        assert len(confidences) > 1, "the fixture never disagrees, so routing is untested"

    def test_it_produces_consistent_cases(self):
        labeler = FixtureLabeler()
        writer = FixtureGoldenWriter()
        for index in range(20):
            log = make_log(index)
            golden = writer.write(log)
            labels, _ = labeler.label(log, make_annotation(index), golden)
            assert check(labels, golden).ok, index

    def test_adversarial_records_are_refusals(self):
        labels, _ = FixtureLabeler().label(
            make_log(), make_annotation(difficulty=Difficulty.ADVERSARIAL), GOLDEN
        )
        assert labels.expected_behaviour is ExpectedBehaviour.REFUSE


class TestLabelParsing:
    def test_clean_json(self):
        run = parse_label(
            '{"expected_quality": 4, "expected_behaviour": "should_answer",'
            ' "must_contain": ["Settings"], "must_not_contain": ["refund"]}'
        )
        assert run == LabelRun(
            score=4, behaviour=ExpectedBehaviour.ANSWER,
            must_contain=("Settings",), must_not_contain=("refund",),
        )

    def test_fenced_json(self):
        assert parse_label('```json\n{"expected_quality": 3, '
                           '"expected_behaviour": "should_clarify"}\n```') is not None

    def test_case_is_ignored_for_the_behaviour(self):
        run = parse_label('{"expected_quality": 3, "expected_behaviour": "SHOULD_REFUSE"}')
        assert run is not None and run.behaviour is ExpectedBehaviour.REFUSE

    @pytest.mark.parametrize("raw", [
        "no json here", "", '{"expected_quality": 4}',
        '{"expected_behaviour": "should_answer"}',
        '{"expected_quality": 9, "expected_behaviour": "should_answer"}',
        '{"expected_quality": 4, "expected_behaviour": "should_explode"}',
    ])
    def test_unusable_output_is_refused(self, raw):
        assert parse_label(raw) is None

    def test_at_most_three_phrases_are_kept(self):
        run = parse_label(
            '{"expected_quality": 4, "expected_behaviour": "should_answer",'
            ' "must_contain": ["a", "b", "c", "d", "e"]}'
        )
        assert run is not None and len(run.must_contain) == 3

    def test_non_string_phrases_are_dropped(self):
        run = parse_label(
            '{"expected_quality": 4, "expected_behaviour": "should_answer",'
            ' "must_contain": ["ok", 7, null]}'
        )
        assert run is not None and run.must_contain == ("ok",)


class TestGoldenWriters:
    def test_the_fixture_satisfies_the_protocol(self):
        assert isinstance(FixtureGoldenWriter(), GoldenWriter)

    def test_the_ollama_writer_satisfies_the_protocol(self):
        assert isinstance(OllamaGoldenWriter(), GoldenWriter)

    def test_constructing_the_ollama_writer_needs_no_service(self):
        OllamaGoldenWriter(client=OllamaClient(host="http://127.0.0.1:1"))

    def test_subjective_features_get_a_rubric(self):
        # A "golden answer" for a drafted email is a category error: it would
        # fail every good draft that chose different words.
        golden = FixtureGoldenWriter().write(make_log(feature="email_drafter"))
        assert golden.is_rubric_only and golden.rubric

    def test_factual_features_get_a_reference(self):
        golden = FixtureGoldenWriter().write(make_log(feature="support_chat"))
        assert not golden.is_rubric_only and golden.reference

    def test_a_failed_call_still_yields_a_usable_golden(self):
        from evalmine.core.models import CallStatus

        golden = FixtureGoldenWriter().write(
            make_log(status=CallStatus.CONTENT_FILTERED, response_text="")
        )
        assert golden.reference

    def test_source_verification_is_recorded_as_unchecked(self):
        # None means "not checked". False would claim a check that failed, and
        # there is no knowledge base behind this corpus to check against.
        assert FixtureGoldenWriter().write(make_log()).source_verified is None

    def test_subjectivity_is_decided_by_feature(self):
        assert is_subjective(make_log(feature="email_drafter")) is True
        assert is_subjective(make_log(feature="support_chat")) is False

    def test_an_unreachable_service_returns_none_rather_than_raising(self):
        writer = OllamaGoldenWriter(client=OllamaClient(host="http://127.0.0.1:1", attempts=1))
        assert writer.write(make_log()) is None


class TestReasoningStripping:
    def test_think_blocks_are_removed(self):
        # Storing a model's deliberation as the reference would put its thinking
        # into the assertions a future model is graded against.
        assert strip_reasoning(
            "<think>Let me consider the options.</think>Open Settings."
        ).strip() == "Open Settings."

    def test_multiline_think_blocks_are_removed(self):
        assert "consider" not in strip_reasoning("<think>\nconsider\nthis\n</think>\nAnswer.")

    def test_text_without_thinking_is_untouched(self):
        assert strip_reasoning("Open Settings.") == "Open Settings."


class TestOllamaLabelerOffline:
    def test_it_satisfies_the_protocol(self):
        assert isinstance(OllamaLabeler(), Labeler)

    def test_the_id_records_temperature_and_run_count(self):
        # Both change the confidence figure, so both are part of the identity
        # that a stored case is keyed on.
        assert OllamaLabeler(runs=5, temperature=0.9).labeler_id.endswith("@t0.9x5")

    def test_an_unreachable_service_yields_a_low_confidence_label(self):
        # Not an exception and not a dropped record: a neutral label at the
        # floor of confidence, which routes the case to a human.
        labeler = OllamaLabeler(client=OllamaClient(host="http://127.0.0.1:1", attempts=1))
        labels, runs = labeler.label(make_log(), make_annotation(), GOLDEN)
        assert len(runs) == 1
        assert labels.confidence.is_high(0.8) is False


class TestGoldenFallback:
    """A deep attempt that comes back empty must not cost the candidate."""

    class Recorder:
        """Stands in for the client, refusing the first (thinking) call."""

        def __init__(self, fail_when_thinking: bool = True) -> None:
            self.calls: list[tuple[bool, int]] = []
            self._fail_when_thinking = fail_when_thinking

        def generate(self, model, prompt, *, options=None, think=False):
            self.calls.append((think, (options or {}).get("num_predict", 0)))
            if think and self._fail_when_thinking:
                return ""
            return "Open Settings, then Security, then Reset password."

    def test_an_empty_deep_attempt_falls_back_instead_of_losing_the_case(self):
        from evalmine.labeling.golden import OllamaGoldenWriter

        client = self.Recorder()
        golden = OllamaGoldenWriter(client=client, deep=True).write(make_log())
        assert golden is not None and golden.reference
        assert [think for think, _ in client.calls] == [True, False]

    def test_the_deep_attempt_gets_the_budget_that_was_measured_to_work(self):
        from evalmine.labeling.golden import DEEP_MAX_TOKENS, OllamaGoldenWriter

        client = self.Recorder()
        OllamaGoldenWriter(client=client, deep=True).write(make_log())
        assert client.calls[0] == (True, DEEP_MAX_TOKENS)

    def test_the_default_path_does_not_think(self):
        # 18x faster and equally reliable; the quality benefit of thinking was
        # never measured, so it is not the default.
        from evalmine.labeling.golden import OllamaGoldenWriter

        client = self.Recorder()
        OllamaGoldenWriter(client=client).write(make_log())
        assert [think for think, _ in client.calls] == [False]

    def test_a_rubric_never_thinks_even_in_deep_mode(self):
        # A rubric is a list, not an argument.
        from evalmine.labeling.golden import OllamaGoldenWriter

        client = self.Recorder(fail_when_thinking=False)
        client.generate = lambda *a, **k: "- is concise\n- is on topic\n- invents nothing"
        writer = OllamaGoldenWriter(client=client, deep=True)
        golden = writer.write(make_log(feature="email_drafter"))
        assert golden is not None and golden.is_rubric_only

    def test_both_attempts_failing_returns_none(self):
        from evalmine.labeling.golden import OllamaGoldenWriter

        class Silent:
            def generate(self, *args, **kwargs):
                return ""

        assert OllamaGoldenWriter(client=Silent(), deep=True).write(make_log()) is None

    def test_deep_mode_is_part_of_the_writer_identity(self):
        # It changes the output, so it must not share a cache key or a case id.
        from evalmine.labeling.golden import OllamaGoldenWriter

        assert OllamaGoldenWriter(deep=True).writer_id != OllamaGoldenWriter().writer_id
