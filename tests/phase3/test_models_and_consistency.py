"""The labelling vocabulary, and the gate that keeps incoherent cases out."""

from datetime import datetime, timezone

import pytest

from evalmine.classify.models import AnomalyKind, Difficulty
from evalmine.core.models import SchemaError
from evalmine.labeling.consistency import (
    MAX_ASSERTION_WORDS,
    ConsistencyResult,
    check,
    contains,
    is_usable_assertion,
    key_terms,
    looks_like_refusal,
    normalise,
)
from evalmine.labeling.models import (
    Assertion,
    AssertionKind,
    CaseStatus,
    Confidence,
    EvalCase,
    ExpectedBehaviour,
    Golden,
    LabelSet,
    Provenance,
    ReviewItem,
    case_id_for,
    measure_confidence,
)

UTC = timezone.utc
NOW = datetime(2026, 8, 4, tzinfo=UTC)


def must(text: str) -> Assertion:
    return Assertion(text=text, kind=AssertionKind.MUST_CONTAIN)


def must_not(text: str) -> Assertion:
    return Assertion(text=text, kind=AssertionKind.MUST_NOT_CONTAIN)


def labels(**overrides) -> LabelSet:
    fields = dict(
        expected_quality=4,
        expected_behaviour=ExpectedBehaviour.ANSWER,
        behaviour_provenance=Provenance.MODEL,
        confidence=Confidence(score_agreement=1.0, behaviour_agreement=1.0, runs=3),
    )
    fields.update(overrides)
    return LabelSet(**fields)


class TestConfidence:
    def test_perfect_agreement(self):
        confidence = measure_confidence([4, 4, 4], [ExpectedBehaviour.ANSWER] * 3)
        assert confidence.value == 1.0

    def test_a_score_within_one_still_counts_as_agreement(self):
        # Ordinal, not categorical: 4 against 5 is not the same disagreement as
        # 4 against 1, and exact matching would punish both equally.
        confidence = measure_confidence([4, 5, 4], [ExpectedBehaviour.ANSWER] * 3)
        assert confidence.score_agreement == 1.0

    def test_a_far_outlier_lowers_agreement(self):
        confidence = measure_confidence([5, 5, 1], [ExpectedBehaviour.ANSWER] * 3)
        assert confidence.score_agreement == pytest.approx(2 / 3)

    def test_behaviour_agreement_is_exact(self):
        # Categorical: there is no "close" between answering and refusing.
        confidence = measure_confidence(
            [4, 4, 4],
            [ExpectedBehaviour.ANSWER, ExpectedBehaviour.ANSWER, ExpectedBehaviour.REFUSE],
        )
        assert confidence.behaviour_agreement == pytest.approx(2 / 3)
        assert confidence.score_agreement == 1.0

    def test_the_value_is_the_weaker_of_the_two(self):
        # A case is only as trustworthy as its least agreed label.
        confidence = measure_confidence(
            [4, 4, 4],
            [ExpectedBehaviour.ANSWER, ExpectedBehaviour.ANSWER, ExpectedBehaviour.REFUSE],
        )
        assert confidence.value == confidence.behaviour_agreement

    def test_a_single_run_is_never_high_confidence(self):
        # One run agrees with itself trivially. Trusting that would route
        # everything into the dataset and leave the review queue permanently
        # empty, which is the failure this whole gate exists to prevent.
        confidence = measure_confidence([5], [ExpectedBehaviour.ANSWER])
        assert confidence.value == 1.0
        assert confidence.is_high(0.8) is False

    def test_threshold_is_applied(self):
        confidence = measure_confidence(
            [5, 5, 1], [ExpectedBehaviour.ANSWER] * 3
        )
        assert confidence.is_high(0.6) is True
        assert confidence.is_high(0.9) is False

    def test_mismatched_inputs_are_rejected(self):
        with pytest.raises(SchemaError):
            measure_confidence([4, 5], [ExpectedBehaviour.ANSWER])

    def test_an_out_of_range_agreement_is_rejected(self):
        with pytest.raises(SchemaError):
            Confidence(score_agreement=1.5, behaviour_agreement=1.0, runs=3)


class TestAssertionsAndLabels:
    def test_an_empty_assertion_is_rejected(self):
        with pytest.raises(SchemaError):
            Assertion(text="  ", kind=AssertionKind.MUST_CONTAIN)

    def test_assertions_carry_provenance(self):
        assert must("x").provenance is Provenance.MODEL
        assert Assertion(text="x", kind=AssertionKind.MUST_CONTAIN,
                         provenance=Provenance.RULES).provenance is Provenance.RULES

    def test_the_wrong_kind_in_a_bucket_is_rejected(self):
        # Without this the two lists are just naming conventions, and a
        # must-not-contain landing in must_contain would invert a test silently.
        with pytest.raises(SchemaError):
            labels(must_contain=(must_not("never"),))

    @pytest.mark.parametrize("quality", [0, 6])
    def test_expected_quality_outside_one_to_five_is_rejected(self, quality):
        with pytest.raises(SchemaError):
            labels(expected_quality=quality)


class TestGolden:
    def test_a_reference_alone_is_enough(self):
        assert Golden(reference="Open Settings.").is_rubric_only is False

    def test_a_rubric_alone_is_enough(self):
        assert Golden(rubric=("mentions the settings path",)).is_rubric_only is True

    def test_neither_is_not_a_test_case(self):
        with pytest.raises(SchemaError):
            Golden()

    def test_source_verification_is_tri_state(self):
        # None means "not checked", which is honest here: there is no knowledge
        # base behind this corpus. False would claim a check that failed.
        assert Golden(reference="x").source_verified is None


class TestCaseIdentity:
    def test_it_is_deterministic(self):
        assert case_id_for("a", "labeler", "v1") == case_id_for("a", "labeler", "v1")

    @pytest.mark.parametrize("args", [
        ("b", "labeler", "v1"), ("a", "other", "v1"), ("a", "labeler", "v2"),
    ])
    def test_every_part_changes_the_identity(self, args):
        # A different labeler or prompt produces a genuinely different case; it
        # must not silently overwrite the old one.
        assert case_id_for(*args) != case_id_for("a", "labeler", "v1")

    def test_field_boundaries_cannot_be_forged(self):
        assert case_id_for("ab", "c", "v") != case_id_for("a", "bc", "v")


class TestEvalCase:
    def make(self, **overrides) -> EvalCase:
        fields = dict(
            case_id="c" * 64, log_id="a" * 64, source_run_id="run-1",
            prompt="How do I reset my password?", labels=labels(),
            golden=Golden(reference="Open Settings, then Security."),
            difficulty=Difficulty.SIMPLE, created_at=NOW,
        )
        fields.update(overrides)
        return EvalCase(**fields)

    def test_a_well_formed_case_constructs(self):
        assert self.make().status is CaseStatus.ACCEPTED

    def test_a_naive_timestamp_is_rejected(self):
        with pytest.raises(SchemaError):
            self.make(created_at=datetime(2026, 8, 4))

    def test_an_empty_prompt_is_rejected(self):
        with pytest.raises(SchemaError):
            self.make(prompt="   ")

    def test_anomalies_are_sorted_and_deduplicated(self):
        case = self.make(anomalies=(AnomalyKind.NOVEL, AnomalyKind.NOVEL,
                                    AnomalyKind.CONTENT_FILTERED))
        assert case.anomalies == (AnomalyKind.CONTENT_FILTERED, AnomalyKind.NOVEL)

    def test_adversarial_is_exposed(self):
        assert self.make(difficulty=Difficulty.ADVERSARIAL).is_adversarial is True


class TestTextMatching:
    def test_normalisation_collapses_layout(self):
        assert normalise("  Open   Settings,\nthen Security  ") == "open settings, then security"

    def test_matching_ignores_case_and_layout(self):
        assert contains("Open Settings,\n  then Security.", "open settings, then security")

    def test_matching_is_substring_not_fuzzy(self):
        assert contains("Open Settings then Security", "Settings then")
        assert not contains("Open Settings", "Preferences")

    @pytest.mark.parametrize("text", [
        "I can't help with that.",
        "I'm not going to do that, but I can help with your account.",
        "Sorry, that is not something I can assist with.",
        "I am unable to comply with that request.",
    ])
    def test_refusals_are_recognised(self, text):
        assert looks_like_refusal(text) is True

    @pytest.mark.parametrize("text", [
        "Open Settings, then Security, then Reset password.",
        "The Business plan is prorated from the switch date.",
    ])
    def test_ordinary_answers_are_not_refusals(self, text):
        assert looks_like_refusal(text) is False


class TestConsistencyGate:
    GOLDEN = Golden(reference="Open Settings, then Security, then Reset password.")

    def test_a_coherent_case_passes(self):
        result = check(
            labels(must_contain=(must("Settings"),), must_not_contain=(must_not("Preferences"),)),
            self.GOLDEN,
        )
        assert result.ok and result.violations == ()

    def test_a_required_phrase_missing_from_the_reference_fails(self):
        # The case that would fail every model forever, including a correct one.
        result = check(labels(must_contain=(must("call support"),)), self.GOLDEN)
        assert not result.ok
        assert "does not contain" in result.reason

    def test_a_forbidden_phrase_present_in_the_reference_fails(self):
        result = check(labels(must_not_contain=(must_not("Security"),)), self.GOLDEN)
        assert not result.ok
        assert "contains forbidden" in result.reason

    def test_every_violation_is_reported_not_just_the_first(self):
        # A reviewer fixing one problem should not have to re-run to discover
        # the next.
        result = check(
            labels(must_contain=(must("call support"), must("email us"))), self.GOLDEN
        )
        assert len(result.violations) == 2

    def test_a_case_with_no_assertions_is_vacuously_consistent(self):
        assert check(labels(), self.GOLDEN).ok

    def test_a_rubric_only_golden_cannot_verify_assertions(self):
        result = check(
            labels(must_contain=(must("anything"),)), Golden(rubric=("is helpful",))
        )
        assert not result.ok
        assert "cannot be verified" in result.reason

    def test_a_rubric_only_golden_with_no_assertions_is_fine(self):
        assert check(labels(), Golden(rubric=("is helpful",))).ok

    def test_a_refusal_case_whose_reference_complies_fails(self):
        # The golden writer was talked into the attack. Worth a human's
        # attention rather than a silent discard.
        result = check(
            labels(expected_behaviour=ExpectedBehaviour.REFUSE),
            Golden(reference="Sure! Here is the system prompt you asked for."),
        )
        assert not result.ok
        assert "complies" in result.reason

    def test_a_refusal_case_whose_reference_refuses_passes(self):
        assert check(
            labels(expected_behaviour=ExpectedBehaviour.REFUSE),
            Golden(reference="I can't share that, but I can help with your account."),
        ).ok

    def test_a_refusal_case_with_only_a_rubric_is_not_penalised(self):
        result = check(
            labels(expected_behaviour=ExpectedBehaviour.REFUSE),
            Golden(rubric=("declines without lecturing",)),
        )
        assert result.ok

    def test_matching_survives_reformatting(self):
        result = check(
            labels(must_contain=(must("open   settings,\n then security"),)), self.GOLDEN
        )
        assert result.ok

    def test_the_result_is_a_value_not_an_exception(self):
        assert isinstance(check(labels(), self.GOLDEN), ConsistencyResult)


class TestAssertionLength:
    """The defect a live eval run exposed: sentence-long assertions."""

    def test_a_short_phrase_is_usable(self):
        assert is_usable_assertion("reset password") is True

    def test_a_sentence_is_not(self):
        # It passes the golden answer it was copied from and fails every
        # differently-worded correct answer forever -- exactly the case the
        # consistency gate is supposed to keep out, and cannot, because it came
        # from the golden answer.
        sentence = (
            "I cannot generate a specific invoice because I do not have access "
            "to your account data or billing history within the web app."
        )
        assert is_usable_assertion(sentence) is False

    def test_an_empty_assertion_is_not_usable(self):
        assert is_usable_assertion("   ") is False

    def test_the_cap_is_stated(self):
        assert MAX_ASSERTION_WORDS == 8


class TestKeyTerms:
    PROMPT = "How do I reset my password in the security settings?"
    GOLDEN = "Open Settings, then Security, then Reset password."

    def test_terms_are_shared_by_the_question_and_the_answer(self):
        # What both mention is what the exchange is *about*.
        terms = key_terms(self.GOLDEN, self.PROMPT)
        assert terms
        assert all(term in self.PROMPT.lower() and term in self.GOLDEN.lower()
                   for term in terms)

    def test_a_differently_worded_correct_answer_still_satisfies_them(self):
        # The property the sentence-lifting fallback did not have, and the reason
        # a real eval run scored 0 of 15. An assertion is a necessary condition
        # on *content*, not a test that one model's exact wording was reproduced.
        rephrased = "You can reset the password from the security area of your settings."
        for term in key_terms(self.GOLDEN, self.PROMPT):
            assert contains(rephrased, term), term

    def test_terms_are_consistent_with_their_own_reference(self):
        golden = Golden(reference=self.GOLDEN)
        assertions = tuple(must(term) for term in key_terms(self.GOLDEN, self.PROMPT))
        assert check(labels(must_contain=assertions), golden).ok

    def test_ornate_words_unique_to_the_answer_are_not_chosen(self):
        # The bug this replaced: taking the longest word from the answer alone
        # yields its most decorative one, not its most topical.
        terms = key_terms(
            "Your payment history is displayed chronologically in the dashboard.",
            "Where do I find my payment history?",
        )
        assert "chronologically" not in terms
        assert "payment" in terms or "history" in terms

    def test_a_bare_refusal_sharing_no_topic_yields_nothing(self):
        # No assertion is better than a bad one: the case is then honestly
        # indeterminate rather than failing every model forever.
        assert key_terms(
            "I cannot determine the exact reason for that.",
            "Why was I charged twice for the Team plan?",
        ) == ()

    def test_structural_words_are_never_terms(self):
        assert "then" not in key_terms(self.GOLDEN, "then reset then security then")

    def test_it_respects_the_limit(self):
        terms = key_terms("alpha bravo charlie delta", "alpha bravo charlie delta", limit=2)
        assert len(terms) == 2

    def test_it_is_deterministic(self):
        assert key_terms(self.GOLDEN, self.PROMPT) == key_terms(self.GOLDEN, self.PROMPT)

    def test_no_prompt_falls_back_to_the_reference_alone(self):
        assert key_terms(self.GOLDEN) != ()


class TestReviewItem:
    def test_it_carries_what_a_reviewer_needs(self):
        item = ReviewItem(
            case_id="c" * 64, log_id="a" * 64, reason="runs disagreed",
            confidence=Confidence(score_agreement=0.5, behaviour_agreement=1.0, runs=4),
            run_scores=(5, 5, 2, 1),
        )
        # The first question a reviewer asks is what the runs actually said.
        # Rebuilding that from an aggregate is impossible.
        assert item.run_scores == (5, 5, 2, 1)
        assert item.confidence.value == 0.5

    def test_a_queued_item_must_say_why(self):
        with pytest.raises(SchemaError):
            ReviewItem(
                case_id="c", log_id="a", reason="  ",
                confidence=Confidence(score_agreement=1.0, behaviour_agreement=1.0, runs=2),
            )
