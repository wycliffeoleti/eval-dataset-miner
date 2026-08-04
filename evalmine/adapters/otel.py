"""OpenTelemetry traces in OTLP/JSON, read through the GenAI semantic conventions.

Mapping against a published standard rather than an invented shape is the point:
any application already carrying OpenTelemetry GenAI instrumentation is
ingestible without writing a bespoke exporter for it.

Two shapes of message content are in the wild — ``gen_ai.prompt`` /
``gen_ai.completion`` span attributes, and the newer ``gen_ai.*.message`` /
``gen_ai.choice`` span events — because the convention moved content off
attributes partway through. Both are read; attributes win when both are present.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Mapping

from evalmine.adapters.base import ReadResult, SourceRecord
from evalmine.core.validation import Rejected

# OTLP status codes: 0 unset, 1 ok, 2 error.
_STATUS_ERROR = 2

_ROLE_EVENTS = {
    "gen_ai.user.message": "user_prompt",
    "gen_ai.system.message": "system_prompt",
    "gen_ai.choice": "response_text",
    "gen_ai.assistant.message": "response_text",
}


def decode_attribute(value: Mapping[str, Any]) -> Any:
    """Unwrap one OTLP ``AnyValue``.

    ``intValue`` arrives as a *string* — OTLP/JSON encodes 64-bit integers that
    way to survive JavaScript's number precision. It is left as a string here and
    coerced by validation, so number parsing stays in one place.
    """
    for key in ("stringValue", "boolValue", "doubleValue", "intValue"):
        if key in value:
            return value[key]
    if "arrayValue" in value:
        return [decode_attribute(item) for item in value["arrayValue"].get("values", [])]
    return None


def decode_attributes(attributes: Any) -> dict[str, Any]:
    if not isinstance(attributes, list):
        return {}
    decoded: dict[str, Any] = {}
    for entry in attributes:
        if isinstance(entry, Mapping) and "key" in entry:
            decoded[entry["key"]] = decode_attribute(entry.get("value") or {})
    return decoded


class OtelSource:
    def __init__(self, path: str | Path, *, synthetic: bool) -> None:
        self._path = Path(path)
        self._synthetic = synthetic

    @property
    def synthetic(self) -> bool:
        return self._synthetic

    def read(self) -> Iterator[ReadResult]:
        try:
            payload = json.loads(self._path.read_text(encoding="utf-8"))
        except OSError as error:
            yield Rejected(
                reason=f"cannot read source file: {error.strerror or error}",
                source=f"otel:{self._path}",
            )
            return
        except json.JSONDecodeError as error:
            yield Rejected(reason=f"invalid OTLP JSON: {error.msg}", source=f"otel:{self._path}")
            return

        for index, resource_span in enumerate(payload.get("resourceSpans", [])):
            resource = decode_attributes(
                (resource_span.get("resource") or {}).get("attributes")
            )
            for scope_span in resource_span.get("scopeSpans", []):
                for position, span in enumerate(scope_span.get("spans", [])):
                    result = self._read_span(span, resource, f"{index}.{position}")
                    if result is not None:
                        yield result

    def _read_span(
        self, span: Mapping[str, Any], resource: Mapping[str, Any], position: str
    ) -> ReadResult | None:
        attributes = decode_attributes(span.get("attributes"))
        # A real trace file is mostly HTTP and database spans. Skipping them
        # silently keeps genuine failures visible in the ingest report instead of
        # buried under thousands of "not an LLM call" rejections.
        if "gen_ai.system" not in attributes and "gen_ai.request.model" not in attributes:
            return None

        source = f"otel:{self._path}#{span.get('spanId') or position}"
        start = _nanos(span.get("startTimeUnixNano"))
        if start is None:
            return Rejected(
                reason="span has no startTimeUnixNano", source=source, field="occurred_at"
            )
        end = _nanos(span.get("endTimeUnixNano"))

        events = self._read_events(span.get("events"))
        finish_reasons = attributes.get("gen_ai.response.finish_reasons") or []
        if isinstance(finish_reasons, str):
            finish_reasons = [finish_reasons]
        finish_reason = finish_reasons[0] if finish_reasons else None

        raw: dict[str, Any] = {
            "occurred_at": start,
            "provider": attributes.get("gen_ai.system"),
            "model": attributes.get("gen_ai.request.model")
            or attributes.get("gen_ai.response.model"),
            "feature": attributes.get("app.feature") or resource.get("service.name"),
            "user_prompt": attributes.get("gen_ai.prompt") or events.get("user_prompt"),
            "response_text": attributes.get("gen_ai.completion") or events.get("response_text"),
            "system_prompt": attributes.get("gen_ai.system_instructions")
            or events.get("system_prompt"),
            "prompt_tokens": attributes.get("gen_ai.usage.input_tokens"),
            "completion_tokens": attributes.get("gen_ai.usage.output_tokens"),
            "temperature": attributes.get("gen_ai.request.temperature"),
            "top_p": attributes.get("gen_ai.request.top_p"),
            "max_tokens": attributes.get("gen_ai.request.max_tokens"),
            "session_id": attributes.get("gen_ai.conversation.id"),
            "finish_reason": finish_reason,
            "latency_ms": _duration_ms(start, end),
            "status": _status(span, attributes, finish_reason),
        }
        return SourceRecord(
            raw={key: value for key, value in raw.items() if value is not None}, source=source
        )

    def _read_events(self, events: Any) -> dict[str, str]:
        found: dict[str, str] = {}
        if not isinstance(events, list):
            return found
        for event in events:
            field = _ROLE_EVENTS.get(event.get("name", ""))
            if field is None or field in found:
                continue
            attributes = decode_attributes(event.get("attributes"))
            content = attributes.get("content") or attributes.get("gen_ai.event.content")
            if content:
                found[field] = content
        return found


def _nanos(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _duration_ms(start: int, end: int | None) -> int:
    if end is None or end < start:
        # A clock adjustment mid-span produces an end before the start. Zero is
        # the honest answer; a negative latency would be rejected downstream and
        # lose an otherwise complete record.
        return 0
    return (end - start) // 1_000_000


def _status(span: Mapping[str, Any], attributes: Mapping[str, Any], finish_reason: str | None) -> str:
    if finish_reason and "content_filter" in str(finish_reason):
        return "content_filtered"
    code = (span.get("status") or {}).get("code")
    if code == _STATUS_ERROR or str(code) == str(_STATUS_ERROR):
        # A timeout selects for a latency eval case and a generic error for a
        # correctness one; collapsing them loses the distinction that decides
        # which kind of eval the record becomes.
        if "timeout" in str(attributes.get("error.type", "")).lower():
            return "timeout"
        return "error"
    return "ok"
