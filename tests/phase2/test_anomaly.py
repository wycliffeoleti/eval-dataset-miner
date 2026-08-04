"""Edge-case detection."""

import pytest

from evalmine.classify.anomaly import AnomalyConfig, LengthThresholds, detect
from evalmine.classify.models import NOISE_CLUSTER, AnomalyKind
from evalmine.core.models import CallStatus, FeedbackSignal, SchemaError

from .conftest import make_log


def thresholds_for(logs) -> LengthThresholds:
    return LengthThresholds.of(logs, AnomalyConfig())


@pytest.fixture
def population():
    """100 successful logs with response lengths from 20 to 218 characters."""
    return [
        make_log(index, response_text="x" * (20 + index * 2))
        for index in range(100)
    ]


@pytest.fixture
def thresholds(population):
    return thresholds_for(population)


def detect_for(log, thresholds, cluster_id=1, probability=0.9):
    return detect(
        log, cluster_id=cluster_id, cluster_probability=probability, thresholds=thresholds
    )


class TestNovelty:
    def test_an_unclustered_prompt_is_novel(self, thresholds):
        found = detect_for(make_log(), thresholds, cluster_id=NOISE_CLUSTER, probability=0.0)
        assert AnomalyKind.NOVEL in found

    def test_a_weakly_held_member_is_low_confidence(self, thresholds):
        found = detect_for(make_log(), thresholds, cluster_id=2, probability=0.1)
        assert AnomalyKind.LOW_CONFIDENCE in found

    def test_novel_and_low_confidence_are_mutually_exclusive(self, thresholds):
        # A noise point has no membership to be weak about. Reporting both would
        # double-count the same fact in every coverage metric built on these.
        found = detect_for(make_log(), thresholds, cluster_id=NOISE_CLUSTER, probability=0.0)
        assert AnomalyKind.LOW_CONFIDENCE not in found

    def test_a_confident_member_is_neither(self, thresholds):
        found = detect_for(make_log(), thresholds, cluster_id=2, probability=0.95)
        assert AnomalyKind.NOVEL not in found and AnomalyKind.LOW_CONFIDENCE not in found


class TestFeedbackSignals:
    def test_a_rephrase_retry_is_flagged(self, thresholds):
        log = make_log(feedback=FeedbackSignal(retry_of="b" * 64))
        assert AnomalyKind.REPHRASE_RETRY in detect_for(log, thresholds)

    def test_a_content_filtered_response_is_flagged(self, thresholds):
        log = make_log(status=CallStatus.CONTENT_FILTERED, response_text="")
        assert AnomalyKind.CONTENT_FILTERED in detect_for(log, thresholds)

    def test_a_thumbs_down_alone_is_not_an_anomaly(self, thresholds):
        # Dissatisfaction is already what signal-boosted sampling selects on.
        # Repeating it here would make almost the whole sample an "edge case"
        # and the flag would stop discriminating.
        from evalmine.core.models import Thumbs

        log = make_log(feedback=FeedbackSignal(thumbs=Thumbs.DOWN))
        assert detect_for(log, thresholds) == ()


class TestResponseLength:
    def test_an_unusually_short_response_is_flagged(self, thresholds, population):
        log = make_log(999, response_text="ok")
        assert AnomalyKind.SHORT_RESPONSE in detect_for(log, thresholds)

    def test_an_unusually_long_response_is_flagged(self, thresholds):
        log = make_log(999, response_text="x" * 5000)
        assert AnomalyKind.LONG_RESPONSE in detect_for(log, thresholds)

    def test_a_typical_response_is_not_flagged(self, thresholds):
        log = make_log(999, response_text="x" * 120)
        found = detect_for(log, thresholds)
        assert AnomalyKind.SHORT_RESPONSE not in found
        assert AnomalyKind.LONG_RESPONSE not in found

    def test_thresholds_come_from_the_population_not_a_constant(self):
        # The same 200-character response is unremarkable in a verbose corpus and
        # an outlier in a terse one. A hardcoded threshold gets one of the two
        # wrong, and silently.
        terse = [make_log(i, response_text="x" * 10) for i in range(50)]
        verbose = [make_log(i, response_text="x" * 4000) for i in range(50)]
        log = make_log(999, response_text="x" * 200)
        assert AnomalyKind.LONG_RESPONSE in detect_for(log, thresholds_for(terse))
        assert AnomalyKind.SHORT_RESPONSE in detect_for(log, thresholds_for(verbose))

    def test_a_failed_call_is_not_flagged_as_short(self, thresholds):
        # A timeout has no response by definition. Flagging it "unusually short"
        # buries the real signal, which is already CONTENT_FILTERED or the status.
        log = make_log(status=CallStatus.TIMEOUT, response_text="")
        found = detect_for(log, thresholds)
        assert AnomalyKind.SHORT_RESPONSE not in found

    def test_failed_calls_do_not_drag_the_short_threshold_to_zero(self):
        # If empty failure responses counted, the 5th percentile would be 0 and
        # no real response could ever be short enough to flag.
        logs = [make_log(i, response_text="x" * 100) for i in range(50)]
        logs += [
            make_log(100 + i, status=CallStatus.ERROR, response_text="") for i in range(50)
        ]
        assert thresholds_for(logs).short_at_or_below > 0

    def test_a_population_of_only_failures_flags_nothing_on_length(self):
        logs = [make_log(i, status=CallStatus.ERROR, response_text="") for i in range(20)]
        found = detect_for(make_log(999, response_text="x"), thresholds_for(logs))
        assert AnomalyKind.SHORT_RESPONSE not in found
        assert AnomalyKind.LONG_RESPONSE not in found


class TestCombinations:
    def test_several_reasons_are_all_reported(self, thresholds):
        log = make_log(
            status=CallStatus.CONTENT_FILTERED,
            response_text="",
            feedback=FeedbackSignal(retry_of="c" * 64),
        )
        found = detect_for(log, thresholds, cluster_id=NOISE_CLUSTER, probability=0.0)
        assert set(found) == {
            AnomalyKind.CONTENT_FILTERED,
            AnomalyKind.NOVEL,
            AnomalyKind.REPHRASE_RETRY,
        }

    def test_results_are_sorted_for_reproducibility(self, thresholds):
        log = make_log(
            status=CallStatus.CONTENT_FILTERED,
            response_text="",
            feedback=FeedbackSignal(retry_of="c" * 64),
        )
        found = detect_for(log, thresholds, cluster_id=NOISE_CLUSTER, probability=0.0)
        assert list(found) == sorted(found, key=lambda kind: kind.value)

    def test_an_ordinary_interaction_has_no_anomalies(self, thresholds):
        assert detect_for(make_log(999, response_text="x" * 120), thresholds) == ()


class TestConfigValidation:
    def test_percentiles_must_be_ordered(self):
        with pytest.raises(SchemaError):
            AnomalyConfig(short_response_percentile=0.9, long_response_percentile=0.1)

    def test_confidence_threshold_must_be_a_fraction(self):
        with pytest.raises(SchemaError):
            AnomalyConfig(low_confidence_below=1.5)
