"""Wires the stages together: source -> validate -> redact -> dedup -> store.

The pipeline owns the *order*, and the order is the guarantee. Redaction happens
between validation and storage, unconditionally, so there is no path from a
source to the repository that skips it. The repository refuses unredacted records
anyway, but the two together mean a leak needs both a missing call and a bypassed
constraint.

Nothing in a run raises on bad data. A source that cannot be opened, a corrupt
line, a record that violates the schema — each becomes a counted rejection and
the run continues. A nightly ingest over other people's logs that dies on the
first bad line is a nightly ingest that never finishes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from evalmine.adapters.base import LogSource, SourceRecord
from evalmine.clock import Clock, SystemClock
from evalmine.core.models import InteractionLog
from evalmine.core.validation import Accepted, Rejected, normalize
from evalmine.redaction.engine import Redactor
from evalmine.store.base import LogRepository


@dataclass(frozen=True, slots=True)
class IngestReport:
    read: int = 0
    rejected: int = 0
    stored: int = 0
    duplicates: int = 0
    redaction_hits: int = 0
    records_redacted: int = 0
    #: A bounded sample of rejection reasons, for triage. A run over a broken
    #: exporter can reject millions; keeping every one turns a report into an
    #: out-of-memory kill.
    rejections: tuple[Rejected, ...] = field(default=())

    def __add__(self, other: IngestReport) -> IngestReport:
        return IngestReport(
            read=self.read + other.read,
            rejected=self.rejected + other.rejected,
            stored=self.stored + other.stored,
            duplicates=self.duplicates + other.duplicates,
            redaction_hits=self.redaction_hits + other.redaction_hits,
            records_redacted=self.records_redacted + other.records_redacted,
            rejections=(self.rejections + other.rejections),
        )

    def summary(self) -> str:
        return (
            f"read {self.read} | stored {self.stored} | duplicates {self.duplicates} "
            f"| rejected {self.rejected} | redacted {self.records_redacted} records "
            f"({self.redaction_hits} hits)"
        )


class IngestPipeline:
    def __init__(
        self,
        repository: LogRepository,
        *,
        redactor: Redactor | None = None,
        clock: Clock | None = None,
        batch_size: int = 500,
        keep_rejections: int = 50,
    ) -> None:
        self._repository = repository
        self._redactor = redactor or Redactor()
        self._clock = clock or SystemClock()
        self._batch_size = batch_size
        self._keep_rejections = keep_rejections

    def ingest_all(self, sources: Iterable[LogSource]) -> IngestReport:
        total = IngestReport()
        for source in sources:
            total = total + self.ingest(source)
        return total

    def ingest(self, source: LogSource) -> IngestReport:
        first_seen_at = self._clock.now()
        read = rejected = stored = duplicates = 0
        hits = redacted_records = 0
        kept: list[Rejected] = []
        batch: list[InteractionLog] = []

        def flush() -> tuple[int, int]:
            if not batch:
                return 0, 0
            result = self._repository.add_many(batch, first_seen_at=first_seen_at)
            batch.clear()
            return result.stored, result.duplicates

        for item in source.read():
            read += 1
            if isinstance(item, Rejected):
                rejected += 1
                if len(kept) < self._keep_rejections:
                    kept.append(item)
                continue

            outcome = self._prepare(item, synthetic=source.synthetic)
            if isinstance(outcome, Rejected):
                rejected += 1
                if len(kept) < self._keep_rejections:
                    kept.append(outcome)
                continue

            assert outcome.redaction is not None  # guaranteed by _prepare
            if outcome.redaction.total_hits:
                hits += outcome.redaction.total_hits
                redacted_records += 1
            batch.append(outcome)
            if len(batch) >= self._batch_size:
                just_stored, just_duplicated = flush()
                stored += just_stored
                duplicates += just_duplicated

        just_stored, just_duplicated = flush()
        stored += just_stored
        duplicates += just_duplicated

        return IngestReport(
            read=read,
            rejected=rejected,
            stored=stored,
            duplicates=duplicates,
            redaction_hits=hits,
            records_redacted=redacted_records,
            rejections=tuple(kept),
        )

    def _prepare(self, item: SourceRecord, *, synthetic: bool) -> InteractionLog | Rejected:
        outcome = normalize(item.raw, source=item.source, synthetic=synthetic)
        if isinstance(outcome, Rejected):
            return outcome
        assert isinstance(outcome, Accepted)
        return self._redactor.redact_log(outcome.log)
