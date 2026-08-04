"""The unified log schema every call site is normalized into.

Two invariants are enforced by the type rather than by convention, because both
are the kind of thing that erodes quietly once there is a deadline:

* **Every record declares its provenance.** ``synthetic`` has no default. The
  portfolio narrative for this project claims "simulated production traffic";
  that claim is only honest if the flag is impossible to omit by accident.
* **Redaction status is explicit and tri-state.** ``redaction`` is ``None``
  until the redactor has run, and a *clean* report is a different value from no
  report at all. The repository refuses records whose ``redaction`` is ``None``,
  so unredacted text reaching storage has to be a deliberate act.

Timestamps are normalized to UTC at construction and naive ones are rejected.
Mixed-timezone timestamps do not fail loudly; they silently skew every later
time-window query, and the skew is invisible until two runs are compared.

These are in-memory invariants and they raise. Malformed *input* is a different
problem — expected, not exceptional — and is handled by :mod:`evalmine.core.validation`,
which reports a reason instead of raising.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum

UTC = timezone.utc


class SchemaError(ValueError):
    """A value violates an invariant the schema guarantees to its readers."""


class CallStatus(str, Enum):
    """How the LLM call ended.

    The three failure modes are kept distinct rather than collapsed into a single
    ``error`` because they select for different eval cases: a timeout is a
    latency problem, a content filter is a policy problem, and an error is a
    correctness problem.
    """

    OK = "ok"
    ERROR = "error"
    CONTENT_FILTERED = "content_filtered"
    TIMEOUT = "timeout"

    @property
    def is_failure(self) -> bool:
        return self is not CallStatus.OK


class Thumbs(str, Enum):
    UP = "up"
    DOWN = "down"
    NONE = "none"


def require_aware_utc(moment: datetime, label: str) -> datetime:
    if moment.tzinfo is None or moment.tzinfo.utcoffset(moment) is None:
        raise SchemaError(f"{label} must carry a timezone; got a naive datetime")
    return moment.astimezone(UTC)


def _require_filled(value: str, label: str) -> str:
    if not value.strip():
        raise SchemaError(f"{label} must not be blank")
    return value


@dataclass(frozen=True, slots=True)
class TokenUsage:
    prompt: int
    completion: int

    def __post_init__(self) -> None:
        if self.prompt < 0 or self.completion < 0:
            raise SchemaError("token counts must not be negative")

    @property
    def total(self) -> int:
        return self.prompt + self.completion


@dataclass(frozen=True, slots=True)
class RequestParams:
    """The sampling parameters the call was made with.

    Not named in the guide's schema list, but an eval case that cannot be
    replayed at the temperature it was recorded at is not a reproducible test.
    Three fields, all optional; anything provider-specific is out of scope.
    """

    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class FeedbackSignal:
    """What the user did after seeing the response.

    ``is_negative`` counts the implicit channels — an edit, a rephrase, a
    regeneration — alongside the explicit thumbs-down. Most dissatisfied users
    never click the thumb, so a definition resting on it alone would miss most
    of the dissatisfaction in the corpus, which is precisely the signal the
    signal-boosted sampler exists to find.
    """

    thumbs: Thumbs = Thumbs.NONE
    edited: bool = False
    retry_of: str | None = None
    regenerations: int = 0

    def __post_init__(self) -> None:
        if self.regenerations < 0:
            raise SchemaError("regenerations must not be negative")

    @property
    def is_negative(self) -> bool:
        return (
            self.thumbs is Thumbs.DOWN
            or self.edited
            or self.retry_of is not None
            or self.regenerations > 0
        )


@dataclass(frozen=True, slots=True)
class RedactionHit:
    """One rule firing on one field.

    Deliberately has no field for the matched text. An audit trail that records
    what was redacted is a second copy of the PII, stored in the place people
    are least likely to think to protect.
    """

    field: str
    rule: str
    count: int


@dataclass(frozen=True, slots=True)
class RedactionReport:
    policy_id: str
    hits: tuple[RedactionHit, ...] = ()

    @property
    def total_hits(self) -> int:
        return sum(hit.count for hit in self.hits)


@dataclass(frozen=True, slots=True)
class InteractionLog:
    """One normalized LLM call, whatever call site or log format it came from."""

    log_id: str
    occurred_at: datetime
    feature: str
    model: str
    provider: str
    user_prompt: str
    response_text: str
    status: CallStatus
    latency_ms: int
    tokens: TokenUsage
    synthetic: bool

    system_prompt: str = ""
    params: RequestParams = field(default_factory=RequestParams)
    feedback: FeedbackSignal = field(default_factory=FeedbackSignal)
    session_id: str | None = None
    environment: str = "production"
    source: str = ""
    finish_reason: str | None = None
    redaction: RedactionReport | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "occurred_at", require_aware_utc(self.occurred_at, "occurred_at")
        )
        for label in ("log_id", "feature", "model", "provider"):
            _require_filled(getattr(self, label), label)
        _require_filled(self.user_prompt, "user_prompt")
        if self.latency_ms < 0:
            raise SchemaError("latency_ms must not be negative")
        # A failed call legitimately has no response text, and those records are
        # the most valuable eval candidates in the corpus. A *successful* call
        # with no response text is a broken record, not an interesting one.
        if not self.response_text and self.status is CallStatus.OK:
            raise SchemaError("response_text must not be empty for a successful call")

    def redacted_with(
        self,
        *,
        user_prompt: str,
        response_text: str,
        report: RedactionReport,
        system_prompt: str | None = None,
    ) -> InteractionLog:
        """Return a copy carrying redacted text and the report that produced it.

        ``log_id`` is deliberately preserved. The fingerprint is taken from the
        record as it arrived, for two reasons: the same source log then dedups
        against itself even if the redaction policy changed between runs, and two
        prompts differing only in their PII — which redact to byte-identical
        text — stay distinct instead of colliding and silently losing one.
        """
        return replace(
            self,
            user_prompt=user_prompt,
            response_text=response_text,
            system_prompt=self.system_prompt if system_prompt is None else system_prompt,
            redaction=report,
        )
