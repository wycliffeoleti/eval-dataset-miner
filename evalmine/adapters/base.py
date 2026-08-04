"""The contract every log source satisfies.

An adapter knows one thing: how to get records out of one kind of place. It does
not coerce types, apply defaults, or judge compliance — that is
:mod:`evalmine.core.validation`, in one place, so three adapters cannot drift
into three different notions of a valid record.

Adapters never raise on bad input. A corrupt line, an unreadable file, and a
dead database connection are all *expected* in a nightly run over other people's
logs, and each is reported as a :class:`~evalmine.core.validation.Rejected` so
the run continues and the ingest report names what was lost.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Protocol

from evalmine.core.validation import Rejected

RawRecord = Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class SourceRecord:
    """One record read from a source, in canonical field names."""

    raw: RawRecord
    source: str


#: What an adapter yields per item: a record, or the reason there isn't one.
ReadResult = SourceRecord | Rejected


class LogSource(Protocol):
    @property
    def synthetic(self) -> bool:
        """Whether this source's traffic is simulated rather than real."""
        ...

    def read(self) -> Iterator[ReadResult]:
        """Yield every record in the source, in order."""
        ...


def dig(record: RawRecord, path: str) -> Any:
    """Follow a dotted path into nested data, or return ``None``.

    Field maps need this because real log records nest: ``usage.prompt_tokens``
    is far more common in the wild than a flat ``prompt_tokens``.
    """
    current: Any = record
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    return current


def apply_field_map(record: RawRecord, field_map: Mapping[str, str] | None) -> dict[str, Any]:
    """Rename a source's fields into canonical ones.

    Unmapped keys are carried through untouched: a source that already uses a
    canonical name should not have to say so. A mapped path that is absent stays
    absent — reporting it is validation's job, and it names the field.
    """
    if not field_map:
        return dict(record)
    mapped = dict(record)
    for canonical, path in field_map.items():
        value = dig(record, path)
        if value is not None:
            mapped[canonical] = value
    return mapped
