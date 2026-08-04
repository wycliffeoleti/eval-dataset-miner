"""Raw source records into schema-compliant logs, or a reason why not.

A malformed record in a log file is expected, not exceptional. Validation
therefore reports a rejection rather than raising: one bad line must never take
down a nightly ingest of half a million.
"""

from datetime import datetime, timezone

import pytest

from evalmine.core.models import CallStatus, Thumbs
from evalmine.core.validation import Accepted, Rejected, normalize

UTC = timezone.utc


def raw(**overrides) -> dict:
    record = {
        "occurred_at": "2026-07-01T12:00:00+00:00",
        "feature": "support_chat",
        "model": "qwen3.5:9b",
        "provider": "ollama",
        "user_prompt": "How do I reset my password?",
        "response_text": "Open Settings, then Security.",
        "status": "ok",
        "latency_ms": 812,
        "prompt_tokens": 41,
        "completion_tokens": 17,
    }
    record.update(overrides)
    return {k: v for k, v in record.items() if v is not _OMIT}


_OMIT = object()


class TestHappyPath:
    def test_a_complete_record_is_accepted(self):
        result = normalize(raw(), source="jsonl:a.jsonl#1", synthetic=True)
        assert isinstance(result, Accepted)
        log = result.log
        assert log.feature == "support_chat"
        assert log.status is CallStatus.OK
        assert log.tokens.total == 58
        assert log.source == "jsonl:a.jsonl#1"

    def test_log_id_is_the_content_fingerprint(self):
        a = normalize(raw(), source="jsonl:a.jsonl#1", synthetic=True)
        b = normalize(raw(), source="otel:b.json#9", synthetic=True)
        assert isinstance(a, Accepted) and isinstance(b, Accepted)
        assert a.log.log_id == b.log.log_id, "same interaction, two source files"

    def test_optional_blocks_are_parsed(self):
        result = normalize(
            raw(
                system_prompt="You are terse.",
                session_id="s-42",
                finish_reason="stop",
                temperature=0.2,
                top_p=0.9,
                max_tokens=512,
                thumbs="down",
                edited=True,
                retry_of="c" * 64,
                regenerations=2,
                environment="staging",
            ),
            source="jsonl:a.jsonl#1",
            synthetic=False,
        )
        assert isinstance(result, Accepted)
        log = result.log
        assert log.system_prompt == "You are terse."
        assert log.params.temperature == 0.2
        assert log.params.max_tokens == 512
        assert log.feedback.thumbs is Thumbs.DOWN
        assert log.feedback.edited is True
        assert log.feedback.regenerations == 2
        assert log.environment == "staging"
        assert log.synthetic is False


class TestSyntheticDeclaration:
    def test_caller_declares_when_the_record_is_silent(self):
        result = normalize(raw(), source="s", synthetic=True)
        assert isinstance(result, Accepted) and result.log.synthetic is True

    def test_record_wins_when_it_declares(self):
        # A generator that stamps synthetic=true into its own output must not be
        # laundered into looking real by an ingest configured with synthetic=False.
        result = normalize(raw(synthetic=True), source="s", synthetic=False)
        assert isinstance(result, Accepted) and result.log.synthetic is True


class TestTimestampCoercion:
    @pytest.mark.parametrize(
        "value",
        [
            "2026-07-01T12:00:00+00:00",
            "2026-07-01T12:00:00Z",
            "2026-07-01T14:00:00+02:00",
            1782907200,  # epoch seconds
            1782907200000,  # epoch milliseconds
            1782907200000000000,  # epoch nanoseconds, as OTLP emits
        ],
    )
    def test_every_accepted_encoding_lands_on_the_same_instant(self, value):
        result = normalize(raw(occurred_at=value), source="s", synthetic=True)
        assert isinstance(result, Accepted), result
        assert result.log.occurred_at == datetime(2026, 7, 1, 12, 0, tzinfo=UTC)

    def test_naive_timestamp_is_rejected_rather_than_guessed(self):
        # Assuming UTC for a naive timestamp is a silent, unrecoverable data
        # error. Rejecting it makes the ambiguity visible in the ingest report.
        result = normalize(raw(occurred_at="2026-07-01T12:00:00"), source="s", synthetic=True)
        assert isinstance(result, Rejected)
        assert result.field == "occurred_at"

    def test_unparseable_timestamp_is_rejected(self):
        result = normalize(raw(occurred_at="last tuesday"), source="s", synthetic=True)
        assert isinstance(result, Rejected)


class TestRejection:
    @pytest.mark.parametrize(
        "field", ["feature", "model", "provider", "user_prompt", "occurred_at"]
    )
    def test_missing_required_field_is_rejected_naming_the_field(self, field):
        result = normalize(raw(**{field: _OMIT}), source="s", synthetic=True)
        assert isinstance(result, Rejected)
        assert result.field == field
        assert field in result.reason

    def test_unknown_status_is_rejected(self):
        result = normalize(raw(status="weird"), source="s", synthetic=True)
        assert isinstance(result, Rejected)
        assert result.field == "status"

    def test_non_numeric_latency_is_rejected(self):
        result = normalize(raw(latency_ms="fast"), source="s", synthetic=True)
        assert isinstance(result, Rejected)
        assert result.field == "latency_ms"

    def test_negative_latency_is_rejected(self):
        result = normalize(raw(latency_ms=-5), source="s", synthetic=True)
        assert isinstance(result, Rejected)

    def test_rejection_carries_the_source_for_triage(self):
        result = normalize(raw(model=_OMIT), source="jsonl:a.jsonl#77", synthetic=True)
        assert isinstance(result, Rejected)
        assert result.source == "jsonl:a.jsonl#77"

    def test_rejection_does_not_echo_the_record(self):
        # A rejection is written to logs and dashboards. Echoing the raw record
        # would push unredacted prompt text into both, which is exactly the
        # leak the redaction stage exists to prevent.
        result = normalize(raw(model=_OMIT), source="s", synthetic=True)
        assert isinstance(result, Rejected)
        assert "reset my password" not in repr(result)

    def test_schema_invariant_violation_becomes_a_rejection_not_an_exception(self):
        result = normalize(
            raw(response_text="", status="ok"), source="s", synthetic=True
        )
        assert isinstance(result, Rejected)
        assert "response_text" in result.reason

    def test_a_failed_call_with_no_response_is_accepted(self):
        result = normalize(
            raw(response_text="", status="timeout", completion_tokens=0),
            source="s",
            synthetic=True,
        )
        assert isinstance(result, Accepted)
        assert result.log.status is CallStatus.TIMEOUT


class TestNumericCoercion:
    def test_numeric_strings_are_accepted(self):
        # JSON logs written by shell tooling routinely quote their numbers.
        result = normalize(
            raw(latency_ms="812", prompt_tokens="41", completion_tokens="17"),
            source="s",
            synthetic=True,
        )
        assert isinstance(result, Accepted)
        assert result.log.latency_ms == 812
        assert result.log.tokens.total == 58

    def test_missing_token_counts_default_to_zero(self):
        result = normalize(
            raw(prompt_tokens=_OMIT, completion_tokens=_OMIT), source="s", synthetic=True
        )
        assert isinstance(result, Accepted)
        assert result.log.tokens.total == 0

    def test_missing_latency_defaults_to_zero(self):
        result = normalize(raw(latency_ms=_OMIT), source="s", synthetic=True)
        assert isinstance(result, Accepted)
        assert result.log.latency_ms == 0

    def test_missing_status_defaults_to_ok(self):
        result = normalize(raw(status=_OMIT), source="s", synthetic=True)
        assert isinstance(result, Accepted)
        assert result.log.status is CallStatus.OK
