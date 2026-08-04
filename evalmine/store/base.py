"""The repository contract, and the serialisation both implementations share.

One rule is enforced by the interface rather than by convention: **an unredacted
record cannot be stored.** ``add`` rejects any log whose ``redaction`` is
``None``. Combined with the schema's tri-state redaction field — where "redacted,
found nothing" is a different value from "never redacted" — a PII leak into the
store has to be a deliberate act rather than a forgotten call.

The serialisation helpers live here so the in-memory and PostgreSQL stores encode
the domain identically. The in-memory store round-trips through them too, rather
than holding objects directly, so a serialisation bug fails the contract suite
with no database running.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Protocol

from evalmine.core.models import (
    CallStatus,
    FeedbackSignal,
    InteractionLog,
    RedactionHit,
    RedactionReport,
    RequestParams,
    Thumbs,
    TokenUsage,
    require_aware_utc,
)


class RepositoryError(Exception):
    """Base class for repository failures."""


class UnredactedRecord(RepositoryError):
    def __init__(self, log_id: str) -> None:
        super().__init__(
            f"refusing to store {log_id[:12]}...: it has no redaction report. "
            "Run it through a Redactor first."
        )
        self.log_id = log_id


@dataclass(frozen=True, slots=True)
class StoredLog:
    """A log as held by the store, with the moment ingestion first saw it.

    ``first_seen_at`` is the store's own clock, not the log's. It is what makes
    corpus *freshness* measurable — what share of the dataset arrived recently —
    independently of when the underlying traffic happened.
    """

    log: InteractionLog
    first_seen_at: datetime


@dataclass(frozen=True, slots=True)
class AddResult:
    stored: int
    duplicates: int

    @property
    def seen(self) -> int:
        return self.stored + self.duplicates


@dataclass(frozen=True, slots=True)
class CorpusStats:
    total: int
    synthetic: int
    redaction_hits: int
    earliest: datetime | None
    latest: datetime | None
    by_feature: tuple[tuple[str, int], ...]
    by_model: tuple[tuple[str, int], ...]
    by_status: tuple[tuple[str, int], ...]


class LogRepository(Protocol):
    def add(self, log: InteractionLog, *, first_seen_at: datetime) -> bool:
        """Store one log. Returns ``False`` if its ``log_id`` is already held."""
        ...

    def add_many(self, logs: Iterable[InteractionLog], *, first_seen_at: datetime) -> AddResult:
        ...

    def get(self, log_id: str) -> StoredLog | None:
        ...

    def count(self) -> int:
        ...

    def query(
        self,
        *,
        feature: str | None = None,
        model: str | None = None,
        status: CallStatus | None = None,
        synthetic: bool | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int | None = None,
    ) -> list[StoredLog]:
        """Logs matching every supplied filter, oldest first, ties broken by id."""
        ...

    def stats(self) -> CorpusStats:
        ...


def ensure_storable(log: InteractionLog) -> None:
    if log.redaction is None:
        raise UnredactedRecord(log.log_id)


def to_row(log: InteractionLog, *, first_seen_at: datetime) -> dict[str, Any]:
    ensure_storable(log)
    assert log.redaction is not None  # narrowed by ensure_storable
    return {
        "log_id": log.log_id,
        "occurred_at": log.occurred_at,
        "first_seen_at": require_aware_utc(first_seen_at, "first_seen_at"),
        "feature": log.feature,
        "model": log.model,
        "provider": log.provider,
        "environment": log.environment,
        "session_id": log.session_id,
        "source": log.source,
        "synthetic": log.synthetic,
        "status": log.status.value,
        "finish_reason": log.finish_reason,
        "latency_ms": log.latency_ms,
        "prompt_tokens": log.tokens.prompt,
        "completion_tokens": log.tokens.completion,
        "system_prompt": log.system_prompt,
        "user_prompt": log.user_prompt,
        "response_text": log.response_text,
        "params": {
            "temperature": log.params.temperature,
            "top_p": log.params.top_p,
            "max_tokens": log.params.max_tokens,
        },
        "feedback": {
            "thumbs": log.feedback.thumbs.value,
            "edited": log.feedback.edited,
            "retry_of": log.feedback.retry_of,
            "regenerations": log.feedback.regenerations,
        },
        "redaction": {
            "policy_id": log.redaction.policy_id,
            "hits": [
                {"field": hit.field, "rule": hit.rule, "count": hit.count}
                for hit in log.redaction.hits
            ],
        },
    }


def from_row(row: dict[str, Any]) -> StoredLog:
    params = row.get("params") or {}
    feedback = row.get("feedback") or {}
    redaction = row.get("redaction") or {}
    log = InteractionLog(
        log_id=row["log_id"],
        occurred_at=row["occurred_at"],
        feature=row["feature"],
        model=row["model"],
        provider=row["provider"],
        user_prompt=row["user_prompt"],
        response_text=row["response_text"],
        status=CallStatus(row["status"]),
        latency_ms=row["latency_ms"],
        tokens=TokenUsage(prompt=row["prompt_tokens"], completion=row["completion_tokens"]),
        synthetic=row["synthetic"],
        system_prompt=row["system_prompt"],
        params=RequestParams(
            temperature=params.get("temperature"),
            top_p=params.get("top_p"),
            max_tokens=params.get("max_tokens"),
        ),
        feedback=FeedbackSignal(
            thumbs=Thumbs(feedback.get("thumbs", "none")),
            edited=bool(feedback.get("edited", False)),
            retry_of=feedback.get("retry_of"),
            regenerations=feedback.get("regenerations", 0),
        ),
        session_id=row["session_id"],
        environment=row["environment"],
        source=row["source"],
        finish_reason=row["finish_reason"],
        redaction=RedactionReport(
            policy_id=redaction.get("policy_id", ""),
            hits=tuple(
                RedactionHit(field=hit["field"], rule=hit["rule"], count=hit["count"])
                for hit in redaction.get("hits", ())
            ),
        ),
    )
    return StoredLog(log=log, first_seen_at=row["first_seen_at"])


def rank(counts: dict[str, int]) -> tuple[tuple[str, int], ...]:
    """Largest first, ties broken by name so two stores cannot disagree on order."""
    return tuple(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
