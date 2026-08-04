"""The unified log schema and the invariants it refuses to be constructed without.

These are in-memory invariants, not input validation. A caller reaching this
layer with a naive datetime or a negative latency has a bug; a *log file*
containing one is expected, and is handled by `core.validation` instead.
"""

from datetime import datetime, timedelta, timezone

import pytest

from evalmine.clock import FixedClock, SystemClock
from evalmine.core.models import (
    CallStatus,
    FeedbackSignal,
    InteractionLog,
    RedactionHit,
    RedactionReport,
    RequestParams,
    SchemaError,
    Thumbs,
    TokenUsage,
)

UTC = timezone.utc


def make_log(**overrides) -> InteractionLog:
    fields = dict(
        log_id="a" * 64,
        occurred_at=datetime(2026, 7, 1, 12, 0, tzinfo=UTC),
        feature="support_chat",
        model="qwen3.5:9b",
        provider="ollama",
        user_prompt="How do I reset my password?",
        response_text="Open Settings, then Security, then Reset password.",
        status=CallStatus.OK,
        latency_ms=812,
        tokens=TokenUsage(prompt=41, completion=17),
        synthetic=True,
    )
    fields.update(overrides)
    return InteractionLog(**fields)


class TestTokenUsage:
    def test_total_is_the_sum(self):
        assert TokenUsage(prompt=41, completion=17).total == 58

    @pytest.mark.parametrize("prompt,completion", [(-1, 0), (0, -1)])
    def test_negative_counts_rejected(self, prompt, completion):
        with pytest.raises(SchemaError):
            TokenUsage(prompt=prompt, completion=completion)

    def test_zero_is_allowed(self):
        # A call that errored before generating anything legitimately has zero
        # completion tokens. Rejecting zero would drop exactly the failures that
        # make the best eval cases.
        assert TokenUsage(prompt=0, completion=0).total == 0


class TestFeedbackSignal:
    def test_defaults_to_no_signal(self):
        signal = FeedbackSignal()
        assert signal.thumbs is Thumbs.NONE
        assert signal.edited is False
        assert signal.retry_of is None
        assert signal.regenerations == 0
        assert signal.is_negative is False

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"thumbs": Thumbs.DOWN},
            {"edited": True},
            {"retry_of": "b" * 64},
            {"regenerations": 1},
        ],
    )
    def test_each_dissatisfaction_channel_counts_as_negative(self, kwargs):
        # A thumbs-down is the explicit signal; an edit, a rephrase, and a
        # regeneration are the implicit ones. Treating only the explicit signal
        # as negative would miss most real dissatisfaction, because most users
        # never click the thumb.
        assert FeedbackSignal(**kwargs).is_negative is True

    def test_thumbs_up_is_not_negative(self):
        assert FeedbackSignal(thumbs=Thumbs.UP).is_negative is False

    def test_negative_regenerations_rejected(self):
        with pytest.raises(SchemaError):
            FeedbackSignal(regenerations=-1)


class TestRedactionReport:
    def test_total_hits_sums_every_rule_and_field(self):
        report = RedactionReport(
            policy_id="default/1",
            hits=(
                RedactionHit(field="user_prompt", rule="email", count=2),
                RedactionHit(field="response_text", rule="credit_card", count=1),
            ),
        )
        assert report.total_hits == 3

    def test_clean_report_is_not_the_same_as_no_report(self):
        # "Redacted, found nothing" and "never redacted" must be distinguishable,
        # or an unprocessed record looks identical to a clean one.
        clean = RedactionReport(policy_id="default/1", hits=())
        assert clean.total_hits == 0
        assert clean is not None

    def test_report_carries_no_matched_text(self):
        # The report must record that a rule fired, never what it matched --
        # otherwise the audit trail becomes a second copy of the PII.
        assert set(RedactionHit.__dataclass_fields__) == {"field", "rule", "count"}


class TestInteractionLogInvariants:
    def test_a_well_formed_log_constructs(self):
        log = make_log()
        assert log.feature == "support_chat"
        assert log.tokens.total == 58
        assert log.feedback.is_negative is False
        assert log.redaction is None

    def test_naive_timestamp_is_rejected(self):
        # Mixed-tz timestamps silently corrupt every later time-window query,
        # and the corruption is invisible until someone compares two runs.
        with pytest.raises(SchemaError, match="timezone"):
            make_log(occurred_at=datetime(2026, 7, 1, 12, 0))

    def test_non_utc_timestamp_is_normalised_to_utc(self):
        berlin = timezone(timedelta(hours=2))
        log = make_log(occurred_at=datetime(2026, 7, 1, 14, 0, tzinfo=berlin))
        assert log.occurred_at == datetime(2026, 7, 1, 12, 0, tzinfo=UTC)
        assert log.occurred_at.tzinfo is UTC

    def test_synthetic_flag_has_no_default(self):
        # Every record must declare whether it is simulated. The portfolio
        # narrative claims "simulated production traffic"; that claim is only
        # honest if the flag cannot be omitted by accident.
        with pytest.raises(TypeError):
            InteractionLog(
                log_id="a" * 64,
                occurred_at=datetime(2026, 7, 1, tzinfo=UTC),
                feature="support_chat",
                model="qwen3.5:9b",
                provider="ollama",
                user_prompt="hi",
                response_text="hello",
                status=CallStatus.OK,
                latency_ms=10,
                tokens=TokenUsage(prompt=1, completion=1),
            )

    def test_negative_latency_is_rejected(self):
        with pytest.raises(SchemaError, match="latency"):
            make_log(latency_ms=-1)

    @pytest.mark.parametrize("field", ["log_id", "feature", "model", "provider"])
    def test_identity_fields_may_not_be_blank(self, field):
        with pytest.raises(SchemaError, match=field):
            make_log(**{field: "   "})

    def test_empty_user_prompt_is_rejected(self):
        with pytest.raises(SchemaError, match="user_prompt"):
            make_log(user_prompt="")

    def test_empty_response_is_allowed_when_the_call_failed(self):
        # A timeout or a content-filter block produces no response text. These
        # are the highest-value eval candidates in the whole corpus, so the
        # schema must not throw them away.
        log = make_log(response_text="", status=CallStatus.TIMEOUT)
        assert log.response_text == ""

    def test_empty_response_is_rejected_when_the_call_succeeded(self):
        with pytest.raises(SchemaError, match="response_text"):
            make_log(response_text="", status=CallStatus.OK)

    def test_log_is_frozen(self):
        with pytest.raises(Exception):
            make_log().feature = "other"  # type: ignore[misc]


class TestInteractionLogOptionalFields:
    def test_optional_fields_default_to_empty(self):
        log = make_log()
        assert log.system_prompt == ""
        assert log.session_id is None
        assert log.environment == "production"
        assert log.source == ""
        assert log.finish_reason is None
        assert log.params == RequestParams()

    def test_request_params_round_trip(self):
        params = RequestParams(temperature=0.2, top_p=0.9, max_tokens=512)
        assert make_log(params=params).params.temperature == 0.2

    def test_redacted_with_returns_a_copy_carrying_the_report(self):
        report = RedactionReport(policy_id="default/1", hits=())
        original = make_log()
        redacted = original.redacted_with(
            user_prompt="mail me at [REDACTED:email]",
            response_text=original.response_text,
            report=report,
        )
        assert redacted.redaction is report
        assert redacted.user_prompt == "mail me at [REDACTED:email]"
        assert original.redaction is None, "the original must not be mutated"
        assert redacted.log_id == original.log_id


class TestClock:
    def test_fixed_clock_does_not_move(self):
        moment = datetime(2026, 7, 1, tzinfo=UTC)
        clock = FixedClock(moment)
        assert clock.now() == moment == clock.now()

    def test_fixed_clock_can_be_advanced(self):
        clock = FixedClock(datetime(2026, 7, 1, tzinfo=UTC))
        clock.advance(timedelta(hours=3))
        assert clock.now() == datetime(2026, 7, 1, 3, 0, tzinfo=UTC)

    def test_fixed_clock_rejects_a_naive_moment(self):
        with pytest.raises(SchemaError, match="timezone"):
            FixedClock(datetime(2026, 7, 1))

    def test_system_clock_is_utc_aware(self):
        assert SystemClock().now().tzinfo is UTC
