"""Raw source records into schema-compliant logs, or a reason why not.

Adapters know file formats; this module knows the schema. An adapter's job ends
once it has produced a flat mapping in canonical field names, and every type
coercion, default, and compliance check happens here — one place, so the three
adapters cannot drift into three different notions of a valid record.

Nothing here raises on bad input. A malformed line in a log file is expected, not
exceptional, and one of them must never take down a nightly ingest of half a
million. The result is a value: :class:`Accepted` or :class:`Rejected`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

from evalmine.core.fingerprint import fingerprint
from evalmine.core.models import (
    CallStatus,
    FeedbackSignal,
    InteractionLog,
    RequestParams,
    SchemaError,
    Thumbs,
    TokenUsage,
)

UTC = timezone.utc

RawRecord = Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class Accepted:
    log: InteractionLog


@dataclass(frozen=True, slots=True)
class Rejected:
    """Why one record was dropped, and where to find it.

    Carries a pointer to the source rather than the record itself. Rejections are
    written to ingest reports and dashboards; echoing the record would push
    unredacted prompt text into both, which is the leak the redaction stage
    exists to prevent.
    """

    reason: str
    source: str
    field: str | None = None


class _Invalid(Exception):
    def __init__(self, reason: str, field: str | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.field = field


def _required_text(raw: RawRecord, name: str) -> str:
    value = raw.get(name)
    if value is None or not str(value).strip():
        raise _Invalid(f"{name} is required", name)
    return str(value)


def _optional_text(raw: RawRecord, name: str, default: str | None = None) -> str | None:
    value = raw.get(name)
    if value is None:
        return default
    return str(value)


def _int(raw: RawRecord, name: str, default: int = 0) -> int:
    value = raw.get(name, default)
    if value is None:
        return default
    try:
        # JSON logs written by shell tooling routinely quote their numbers.
        return int(str(value).strip())
    except (TypeError, ValueError):
        raise _Invalid(f"{name} must be an integer", name) from None


def _optional_number(raw: RawRecord, name: str, cast) -> Any:
    value = raw.get(name)
    if value is None:
        return None
    try:
        return cast(str(value).strip())
    except (TypeError, ValueError):
        raise _Invalid(f"{name} must be numeric", name) from None


def _bool(raw: RawRecord, name: str, default: bool) -> bool:
    value = raw.get(name)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def _timestamp(raw: RawRecord, name: str) -> datetime:
    value = raw.get(name)
    if value is None:
        raise _Invalid(f"{name} is required", name)
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        moment = datetime.fromtimestamp(value / _epoch_divisor(value), tz=UTC)
    else:
        try:
            moment = datetime.fromisoformat(str(value).strip())
        except ValueError:
            raise _Invalid(f"{name} is not a parseable timestamp", name) from None
    if moment.tzinfo is None or moment.tzinfo.utcoffset(moment) is None:
        # Assuming UTC here would be a silent, unrecoverable data error: the
        # record would land on the wrong instant and nothing downstream could
        # tell. Rejecting makes the ambiguity visible in the ingest report.
        raise _Invalid(f"{name} has no timezone; refusing to guess one", name)
    return moment.astimezone(UTC)


def _epoch_divisor(value: float) -> float:
    """Pick the unit of an epoch timestamp from its magnitude.

    Sources disagree: JSON logs use seconds, JavaScript emits milliseconds, and
    OTLP spans are nanoseconds. The ranges are far enough apart that magnitude
    separates them unambiguously for any date this century.
    """
    magnitude = abs(value)
    if magnitude < 1e11:
        return 1.0
    if magnitude < 1e14:
        return 1e3
    if magnitude < 1e17:
        return 1e6
    return 1e9


def _enum(raw: RawRecord, name: str, enum_cls, default):
    value = raw.get(name)
    if value is None:
        return default
    try:
        return enum_cls(str(value).strip().lower())
    except ValueError:
        allowed = ", ".join(member.value for member in enum_cls)
        raise _Invalid(f"{name} must be one of: {allowed}", name) from None


def normalize(raw: RawRecord, *, source: str, synthetic: bool) -> Accepted | Rejected:
    """Coerce one raw record into an :class:`InteractionLog`.

    ``synthetic`` is the caller's declaration for the source being ingested. A
    record that declares the flag itself wins, so a generator that stamps
    ``synthetic: true`` into its own output cannot be laundered into looking like
    real traffic by an ingest configured otherwise.
    """
    try:
        feature = _required_text(raw, "feature")
        model = _required_text(raw, "model")
        provider = _required_text(raw, "provider")
        user_prompt = _required_text(raw, "user_prompt")
        occurred_at = _timestamp(raw, "occurred_at")
        system_prompt = _optional_text(raw, "system_prompt", "") or ""
        response_text = _optional_text(raw, "response_text", "") or ""
        status = _enum(raw, "status", CallStatus, CallStatus.OK)

        log = InteractionLog(
            log_id=fingerprint(
                feature=feature,
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_text=response_text,
            ),
            occurred_at=occurred_at,
            feature=feature,
            model=model,
            provider=provider,
            user_prompt=user_prompt,
            response_text=response_text,
            status=status,
            latency_ms=_int(raw, "latency_ms"),
            tokens=TokenUsage(
                prompt=_int(raw, "prompt_tokens"),
                completion=_int(raw, "completion_tokens"),
            ),
            synthetic=_bool(raw, "synthetic", synthetic),
            system_prompt=system_prompt,
            params=RequestParams(
                temperature=_optional_number(raw, "temperature", float),
                top_p=_optional_number(raw, "top_p", float),
                max_tokens=_optional_number(raw, "max_tokens", int),
            ),
            feedback=FeedbackSignal(
                thumbs=_enum(raw, "thumbs", Thumbs, Thumbs.NONE),
                edited=_bool(raw, "edited", False),
                retry_of=_optional_text(raw, "retry_of"),
                regenerations=_int(raw, "regenerations"),
            ),
            session_id=_optional_text(raw, "session_id"),
            environment=_optional_text(raw, "environment", "production") or "production",
            source=source,
            finish_reason=_optional_text(raw, "finish_reason"),
        )
    except _Invalid as invalid:
        return Rejected(reason=invalid.reason, source=source, field=invalid.field)
    except SchemaError as error:
        # The model's invariants are the same rules, reached from a direction
        # that raises. Reported the same way so callers have one thing to handle.
        return Rejected(reason=str(error), source=source, field=_field_of(str(error)))
    return Accepted(log)


def _field_of(message: str) -> str | None:
    for name in (
        "occurred_at",
        "log_id",
        "feature",
        "model",
        "provider",
        "user_prompt",
        "response_text",
        "latency_ms",
        "token",
        "regenerations",
    ):
        if name in message:
            return name
    return None
