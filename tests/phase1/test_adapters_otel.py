"""OpenTelemetry traces in OTLP/JSON, read through the gen_ai semantic conventions.

Mapping against a published standard rather than an invented shape is the point
of this adapter: anything already instrumented with OpenTelemetry GenAI
instrumentation is ingestible with no bespoke exporter.
"""

import json

from evalmine.adapters.base import SourceRecord
from evalmine.adapters.otel import OtelSource
from evalmine.core.validation import Accepted, Rejected, normalize

START_NANOS = 1782907200_000_000_000  # 2026-07-01T12:00:00Z
END_NANOS = START_NANOS + 812_000_000  # +812 ms


def attr(key, value):
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, int):
        # OTLP/JSON encodes 64-bit integers as strings.
        return {"key": key, "value": {"intValue": str(value)}}
    if isinstance(value, float):
        return {"key": key, "value": {"doubleValue": value}}
    if isinstance(value, list):
        return {"key": key, "value": {"arrayValue": {"values": [{"stringValue": v} for v in value]}}}
    return {"key": key, "value": {"stringValue": value}}


def gen_ai_span(**overrides):
    attributes = {
        "gen_ai.system": "ollama",
        "gen_ai.request.model": "qwen3.5:9b",
        "gen_ai.usage.input_tokens": 41,
        "gen_ai.usage.output_tokens": 17,
        "gen_ai.prompt": "How do I reset my password?",
        "gen_ai.completion": "Open Settings.",
        "gen_ai.request.temperature": 0.2,
        "app.feature": "support_chat",
    }
    attributes.update(overrides.pop("attributes", {}))
    span = {
        "name": "chat qwen3.5:9b",
        "startTimeUnixNano": str(START_NANOS),
        "endTimeUnixNano": str(END_NANOS),
        "attributes": [attr(k, v) for k, v in attributes.items() if v is not None],
    }
    span.update(overrides)
    return span


def write_otlp(path, *spans, resource_attributes=None):
    payload = {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        attr(k, v) for k, v in (resource_attributes or {}).items()
                    ]
                },
                "scopeSpans": [{"spans": list(spans)}],
            }
        ]
    }
    path.write_text(json.dumps(payload))
    return path


class TestSemanticConventionMapping:
    def test_a_gen_ai_span_becomes_a_complete_record(self, tmp_path):
        path = write_otlp(tmp_path / "traces.json", gen_ai_span())
        record = list(OtelSource(path, synthetic=True).read())[0]
        assert isinstance(record, SourceRecord)
        raw = record.raw
        assert raw["provider"] == "ollama"
        assert raw["model"] == "qwen3.5:9b"
        assert raw["feature"] == "support_chat"
        assert raw["user_prompt"] == "How do I reset my password?"
        assert raw["response_text"] == "Open Settings."
        # Still strings here: OTLP/JSON encodes 64-bit ints that way, and number
        # coercion belongs to validation, not to three separate adapters.
        assert raw["prompt_tokens"] == "41"
        assert raw["completion_tokens"] == "17"
        assert raw["temperature"] == 0.2

    def test_latency_comes_from_the_span_duration(self, tmp_path):
        path = write_otlp(tmp_path / "traces.json", gen_ai_span())
        raw = list(OtelSource(path, synthetic=True).read())[0].raw
        assert raw["latency_ms"] == 812

    def test_timestamp_comes_from_the_span_start(self, tmp_path):
        path = write_otlp(tmp_path / "traces.json", gen_ai_span())
        raw = list(OtelSource(path, synthetic=True).read())[0].raw
        result = normalize(raw, source="s", synthetic=True)
        assert isinstance(result, Accepted)
        assert result.log.occurred_at.isoformat() == "2026-07-01T12:00:00+00:00"

    def test_int_attributes_arrive_as_strings_and_still_parse(self, tmp_path):
        # OTLP/JSON encodes 64-bit ints as strings. Reading them as strings and
        # letting validation coerce is what keeps the two layers honest.
        path = write_otlp(tmp_path / "traces.json", gen_ai_span())
        raw = list(OtelSource(path, synthetic=True).read())[0].raw
        result = normalize(raw, source="s", synthetic=True)
        assert isinstance(result, Accepted)
        assert result.log.tokens.total == 58

    def test_feature_falls_back_to_the_resource_service_name(self, tmp_path):
        path = write_otlp(
            tmp_path / "traces.json",
            gen_ai_span(attributes={"app.feature": None}),
            resource_attributes={"service.name": "billing-api"},
        )
        raw = list(OtelSource(path, synthetic=True).read())[0].raw
        assert raw["feature"] == "billing-api"

    def test_prompt_and_completion_can_come_from_span_events(self, tmp_path):
        # The convention moved message content from attributes onto events. Both
        # shapes are in the wild, so both are read.
        span = gen_ai_span(
            attributes={"gen_ai.prompt": None, "gen_ai.completion": None},
            events=[
                {
                    "name": "gen_ai.user.message",
                    "attributes": [attr("content", "Why was I charged twice?")],
                },
                {
                    "name": "gen_ai.choice",
                    "attributes": [attr("content", "A duplicate authorisation.")],
                },
            ],
        )
        raw = list(OtelSource(write_otlp(tmp_path / "t.json", span), synthetic=True).read())[0].raw
        assert raw["user_prompt"] == "Why was I charged twice?"
        assert raw["response_text"] == "A duplicate authorisation."

    def test_system_message_event_becomes_the_system_prompt(self, tmp_path):
        span = gen_ai_span(
            events=[{"name": "gen_ai.system.message", "attributes": [attr("content", "Be terse.")]}]
        )
        raw = list(OtelSource(write_otlp(tmp_path / "t.json", span), synthetic=True).read())[0].raw
        assert raw["system_prompt"] == "Be terse."


class TestStatusMapping:
    def test_a_successful_span_is_ok(self, tmp_path):
        path = write_otlp(tmp_path / "t.json", gen_ai_span(status={"code": 1}))
        assert list(OtelSource(path, synthetic=True).read())[0].raw["status"] == "ok"

    def test_an_error_span_is_an_error(self, tmp_path):
        path = write_otlp(tmp_path / "t.json", gen_ai_span(status={"code": 2}))
        assert list(OtelSource(path, synthetic=True).read())[0].raw["status"] == "error"

    def test_a_timeout_error_type_is_kept_distinct_from_a_generic_error(self, tmp_path):
        # A timeout selects for a latency eval case and a generic error for a
        # correctness one. Collapsing them loses the distinction that decides
        # which eval the record becomes.
        span = gen_ai_span(status={"code": 2}, attributes={"error.type": "timeout"})
        path = write_otlp(tmp_path / "t.json", span)
        assert list(OtelSource(path, synthetic=True).read())[0].raw["status"] == "timeout"

    def test_a_content_filter_finish_reason_is_kept_distinct(self, tmp_path):
        span = gen_ai_span(
            attributes={
                "gen_ai.response.finish_reasons": ["content_filter"],
                "gen_ai.completion": None,
            }
        )
        raw = list(OtelSource(write_otlp(tmp_path / "t.json", span), synthetic=True).read())[0].raw
        assert raw["status"] == "content_filtered"
        assert raw["finish_reason"] == "content_filter"


class TestSpanSelection:
    def test_non_llm_spans_are_skipped_silently(self, tmp_path):
        # A real trace file is mostly HTTP and database spans. Reporting each as
        # a rejection would bury the genuine failures in noise.
        http_span = {
            "name": "GET /health",
            "startTimeUnixNano": str(START_NANOS),
            "endTimeUnixNano": str(END_NANOS),
            "attributes": [attr("http.method", "GET")],
        }
        path = write_otlp(tmp_path / "t.json", http_span, gen_ai_span(), http_span)
        items = list(OtelSource(path, synthetic=True).read())
        assert len(items) == 1
        assert isinstance(items[0], SourceRecord)

    def test_source_reference_identifies_the_span(self, tmp_path):
        path = write_otlp(tmp_path / "t.json", gen_ai_span(spanId="0123456789abcdef"))
        assert list(OtelSource(path, synthetic=True).read())[0].source == (
            f"otel:{path}#0123456789abcdef"
        )

    def test_spans_across_several_resources_are_all_read(self, tmp_path):
        path = tmp_path / "t.json"
        path.write_text(
            json.dumps(
                {
                    "resourceSpans": [
                        {"resource": {}, "scopeSpans": [{"spans": [gen_ai_span()]}]},
                        {
                            "resource": {},
                            "scopeSpans": [
                                {"spans": [gen_ai_span(attributes={"app.feature": "billing"})]}
                            ],
                        },
                    ]
                }
            )
        )
        items = list(OtelSource(path, synthetic=True).read())
        assert [item.raw["feature"] for item in items] == ["support_chat", "billing"]


class TestMalformedInput:
    def test_an_unparseable_file_is_reported_not_raised(self, tmp_path):
        path = tmp_path / "t.json"
        path.write_text("{not json")
        items = list(OtelSource(path, synthetic=True).read())
        assert len(items) == 1 and isinstance(items[0], Rejected)

    def test_a_missing_file_is_reported_not_raised(self, tmp_path):
        items = list(OtelSource(tmp_path / "absent.json", synthetic=True).read())
        assert len(items) == 1 and isinstance(items[0], Rejected)

    def test_a_span_with_no_timestamps_is_rejected(self, tmp_path):
        span = gen_ai_span()
        del span["startTimeUnixNano"]
        path = write_otlp(tmp_path / "t.json", span)
        items = list(OtelSource(path, synthetic=True).read())
        assert len(items) == 1 and isinstance(items[0], Rejected)

    def test_an_end_before_start_yields_no_negative_latency(self, tmp_path):
        span = gen_ai_span(endTimeUnixNano=str(START_NANOS - 1_000_000))
        path = write_otlp(tmp_path / "t.json", span)
        raw = list(OtelSource(path, synthetic=True).read())[0].raw
        assert raw["latency_ms"] == 0
