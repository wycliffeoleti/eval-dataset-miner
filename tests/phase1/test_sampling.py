"""The three sampling strategies.

You don't need every log entry, you need a representative sample. Uniform gives
baseline diversity, stratified guarantees every segment appears, and
signal-boosted oversamples the interactions that went wrong -- which are the ones
worth turning into eval cases.
"""

from collections import Counter
from datetime import datetime, timedelta, timezone

import pytest

from evalmine.core.models import (
    CallStatus,
    FeedbackSignal,
    InteractionLog,
    RedactionReport,
    Thumbs,
    TokenUsage,
)
from evalmine.core.sampling import (
    SamplingMode,
    SamplingPlan,
    SignalWeights,
    percentile,
    sample,
    signal_score,
    stratum_of,
)

UTC = timezone.utc
CLEAN = RedactionReport(policy_id="default/1")
BASE = datetime(2026, 7, 1, tzinfo=UTC)


def make_log(index: int, **overrides) -> InteractionLog:
    fields = dict(
        log_id=str(index).zfill(64),
        occurred_at=BASE + timedelta(minutes=index),
        feature="support_chat",
        model="qwen3.5:9b",
        provider="ollama",
        user_prompt=f"question {index}",
        response_text=f"answer {index}",
        status=CallStatus.OK,
        latency_ms=500,
        tokens=TokenUsage(prompt=10, completion=10),
        synthetic=True,
        redaction=CLEAN,
    )
    fields.update(overrides)
    return InteractionLog(**fields)


def plan(mode: SamplingMode, size: int, **kwargs) -> SamplingPlan:
    return SamplingPlan(mode=mode, size=size, seed=kwargs.pop("seed", 1234), **kwargs)


@pytest.fixture
def population() -> list[InteractionLog]:
    """600 logs: three features, two models, a tenth failing, a tenth disliked."""
    logs = []
    for index in range(600):
        logs.append(
            make_log(
                index,
                feature=("support_chat", "billing_chat", "code_helper")[index % 3],
                model=("qwen3.5:9b", "gemma4:e4b")[index % 2],
                status=CallStatus.ERROR if index % 10 == 0 else CallStatus.OK,
                response_text="" if index % 10 == 0 else f"answer {index}",
                latency_ms=8000 if index % 20 == 0 else 500,
                feedback=(
                    FeedbackSignal(thumbs=Thumbs.DOWN)
                    if index % 10 == 1
                    else FeedbackSignal()
                ),
            )
        )
    return logs


class TestPercentile:
    def test_median_of_an_odd_list(self):
        assert percentile([1, 2, 3, 4, 5], 0.5) == 3

    def test_interpolates_between_neighbours(self):
        assert percentile([0, 10], 0.5) == 5

    def test_endpoints(self):
        assert percentile([1, 2, 3], 0.0) == 1
        assert percentile([1, 2, 3], 1.0) == 3

    def test_an_empty_list_has_no_percentile(self):
        assert percentile([], 0.9) is None

    def test_order_of_input_does_not_matter(self):
        assert percentile([5, 1, 3], 0.5) == percentile([1, 3, 5], 0.5)


class TestSharedBehaviour:
    @pytest.mark.parametrize("mode", list(SamplingMode))
    def test_returns_exactly_the_requested_size(self, population, mode):
        assert len(sample(population, plan(mode, 50))) == 50

    @pytest.mark.parametrize("mode", list(SamplingMode))
    def test_returns_everything_when_the_population_is_smaller(self, population, mode):
        selected = sample(population[:10], plan(mode, 50))
        assert len(selected) == 10

    @pytest.mark.parametrize("mode", list(SamplingMode))
    def test_never_repeats_a_record(self, population, mode):
        selected = sample(population, plan(mode, 200))
        assert len({log.log_id for log in selected}) == 200

    @pytest.mark.parametrize("mode", list(SamplingMode))
    def test_the_same_seed_gives_the_same_sample(self, population, mode):
        first = sample(population, plan(mode, 50, seed=7))
        second = sample(population, plan(mode, 50, seed=7))
        assert [log.log_id for log in first] == [log.log_id for log in second]

    @pytest.mark.parametrize("mode", list(SamplingMode))
    def test_a_different_seed_gives_a_different_sample(self, population, mode):
        first = {log.log_id for log in sample(population, plan(mode, 50, seed=7))}
        second = {log.log_id for log in sample(population, plan(mode, 50, seed=8))}
        assert first != second

    @pytest.mark.parametrize("mode", list(SamplingMode))
    def test_input_order_does_not_change_the_result(self, population, mode):
        # Each record's draw is keyed on its own id rather than on its position,
        # so a store returning rows in a different order -- or a run that filters
        # before sampling -- still yields the same sample.
        forwards = {log.log_id for log in sample(population, plan(mode, 50))}
        backwards = {log.log_id for log in sample(list(reversed(population)), plan(mode, 50))}
        assert forwards == backwards

    @pytest.mark.parametrize("mode", list(SamplingMode))
    def test_an_empty_population_yields_nothing(self, mode):
        assert sample([], plan(mode, 10)) == []

    @pytest.mark.parametrize("mode", list(SamplingMode))
    def test_a_size_of_zero_yields_nothing(self, population, mode):
        assert sample(population, plan(mode, 0)) == []

    @pytest.mark.parametrize("mode", list(SamplingMode))
    def test_results_come_back_in_chronological_order(self, population, mode):
        selected = sample(population, plan(mode, 50))
        assert selected == sorted(selected, key=lambda log: (log.occurred_at, log.log_id))

    def test_a_negative_size_is_rejected(self, population):
        with pytest.raises(ValueError):
            sample(population, plan(SamplingMode.UNIFORM, -1))


class TestUniform:
    def test_the_sample_is_spread_across_the_population(self, population):
        # A "uniform" sampler that returns a contiguous block is not uniform;
        # it would just re-read the same slice of the day every run.
        selected = sample(population, plan(SamplingMode.UNIFORM, 60))
        indices = sorted(int(log.log_id) for log in selected)
        assert indices[0] < 100 and indices[-1] > 500

    def test_segment_proportions_are_roughly_preserved_by_chance(self, population):
        selected = sample(population, plan(SamplingMode.UNIFORM, 300))
        failures = sum(1 for log in selected if log.status.is_failure)
        # The population is 10% failures; uniform must not systematically boost.
        assert 15 <= failures <= 45


class TestStratified:
    def test_every_stratum_present_in_the_population_appears(self, population):
        selected = sample(
            population, plan(SamplingMode.STRATIFIED, 60, strata=("feature", "model", "status"))
        )
        strata = {stratum_of(log, ("feature", "model", "status")) for log in selected}
        expected = {stratum_of(log, ("feature", "model", "status")) for log in population}
        assert strata == expected

    def test_allocation_is_proportional(self, population):
        selected = sample(population, plan(SamplingMode.STRATIFIED, 300, strata=("feature",)))
        counts = {}
        for log in selected:
            counts[log.feature] = counts.get(log.feature, 0) + 1
        # Three features, evenly split in the population.
        assert all(95 <= count <= 105 for count in counts.values()), counts

    def test_allocation_sums_to_exactly_the_requested_size(self, population):
        # Naive rounding of proportional quotas loses or gains records. Largest
        # remainder is what makes the total land on the number asked for.
        for size in (7, 13, 47, 199):
            assert len(sample(population, plan(SamplingMode.STRATIFIED, size))) == size

    def test_a_rare_stratum_is_not_rounded_away(self):
        # 199 common records and one rare one. Proportional rounding alone gives
        # the rare stratum a quota of 0.05 -> 0, and the segment the eval set
        # most needs disappears.
        logs = [make_log(index) for index in range(199)]
        logs.append(make_log(999, feature="rare_feature"))
        selected = sample(logs, plan(SamplingMode.STRATIFIED, 10, strata=("feature",)))
        assert any(log.feature == "rare_feature" for log in selected)

    def test_no_stratum_is_asked_for_more_records_than_it_has(self):
        # 96 records in one stratum and one each in four others, asking for 60.
        # The per-stratum floor pushes the initial allocation past 60, so places
        # have to be handed back -- and never taken from a stratum in a way that
        # asks it for records it does not have.
        logs = [make_log(index) for index in range(96)]
        logs += [make_log(900 + index, feature=f"rare_{index}") for index in range(4)]
        selected = sample(logs, plan(SamplingMode.STRATIFIED, 60, strata=("feature",)))
        counts = Counter(log.feature for log in selected)
        assert len(selected) == 60
        assert set(counts) == {"support_chat", "rare_0", "rare_1", "rare_2", "rare_3"}
        assert all(counts[f"rare_{index}"] == 1 for index in range(4))

    def test_more_strata_than_the_requested_size_still_returns_that_size(self):
        logs = [make_log(index, feature=f"feature_{index}") for index in range(50)]
        assert len(sample(logs, plan(SamplingMode.STRATIFIED, 5, strata=("feature",)))) == 5

    def test_strata_are_configurable(self, population):
        selected = sample(population, plan(SamplingMode.STRATIFIED, 60, strata=("model",)))
        counts = {}
        for log in selected:
            counts[log.model] = counts.get(log.model, 0) + 1
        assert counts == {"qwen3.5:9b": 30, "gemma4:e4b": 30}


class TestSignalScore:
    @pytest.mark.parametrize(
        "overrides",
        [
            {"feedback": FeedbackSignal(thumbs=Thumbs.DOWN)},
            {"feedback": FeedbackSignal(edited=True)},
            {"feedback": FeedbackSignal(retry_of="x" * 64)},
            {"status": CallStatus.ERROR, "response_text": ""},
            {"status": CallStatus.CONTENT_FILTERED, "response_text": ""},
        ],
    )
    def test_each_negative_signal_raises_the_score(self, overrides):
        weights = SignalWeights()
        healthy = signal_score(make_log(0), weights, slow_above_ms=1000)
        assert signal_score(make_log(1, **overrides), weights, slow_above_ms=1000) > healthy

    def test_latency_is_scored_against_the_population_not_a_constant(self):
        weights = SignalWeights()
        log = make_log(0, latency_ms=900)
        # Slow for a fast corpus, unremarkable for a slow one. A hardcoded
        # millisecond threshold is wrong the moment the model or hardware changes.
        assert signal_score(log, weights, slow_above_ms=800) > signal_score(
            log, weights, slow_above_ms=5000
        )

    def test_a_healthy_interaction_still_has_a_positive_weight(self):
        # Zero weight would make healthy interactions unselectable, and an eval
        # set with no passing cases cannot detect a regression -- only a fix.
        assert signal_score(make_log(0), SignalWeights(), slow_above_ms=1000) > 0

    def test_weights_are_configurable(self):
        log = make_log(0, feedback=FeedbackSignal(thumbs=Thumbs.DOWN))
        gentle = signal_score(log, SignalWeights(thumbs_down=1.0), slow_above_ms=1000)
        strong = signal_score(log, SignalWeights(thumbs_down=20.0), slow_above_ms=1000)
        assert strong > gentle


class TestSignalBoosted:
    def test_negative_signals_are_materially_oversampled(self, population):
        size = 120
        boosted = sample(population, plan(SamplingMode.SIGNAL_BOOSTED, size))
        uniform = sample(population, plan(SamplingMode.UNIFORM, size))

        def interesting(logs):
            return sum(
                1 for log in logs if log.status.is_failure or log.feedback.is_negative
            )

        # The population is 20% interesting. Boosting must beat that decisively,
        # or the mode is decoration.
        assert interesting(boosted) > 2 * interesting(uniform)
        assert interesting(boosted) / size > 0.5

    def test_healthy_interactions_are_still_represented(self, population):
        selected = sample(population, plan(SamplingMode.SIGNAL_BOOSTED, 120))
        healthy = [
            log
            for log in selected
            if not log.status.is_failure and not log.feedback.is_negative
        ]
        assert healthy, "an eval set of only failures cannot detect a regression"

    def test_slow_interactions_are_oversampled(self, population):
        selected = sample(
            population, plan(SamplingMode.SIGNAL_BOOSTED, 120, latency_percentile=0.9)
        )
        slow = sum(1 for log in selected if log.latency_ms >= 8000)
        # 5% of the population is slow.
        assert slow / 120 > 0.10

    def test_a_population_with_no_signal_degrades_to_uniform_behaviour(self):
        logs = [make_log(index) for index in range(100)]
        selected = sample(logs, plan(SamplingMode.SIGNAL_BOOSTED, 20))
        assert len(selected) == 20


class TestPlanValidation:
    def test_stratified_requires_at_least_one_stratum_key(self):
        with pytest.raises(ValueError, match="strata"):
            SamplingPlan(mode=SamplingMode.STRATIFIED, size=10, seed=1, strata=())

    def test_an_unknown_stratum_key_is_rejected(self):
        with pytest.raises(ValueError, match="nonexistent"):
            SamplingPlan(mode=SamplingMode.STRATIFIED, size=10, seed=1, strata=("nonexistent",))

    def test_latency_percentile_must_be_a_fraction(self):
        with pytest.raises(ValueError, match="percentile"):
            SamplingPlan(mode=SamplingMode.SIGNAL_BOOSTED, size=10, seed=1, latency_percentile=90)
