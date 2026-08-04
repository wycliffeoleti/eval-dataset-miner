"""Injectable time.

Ingestion stamps a first-seen time and the traffic generator lays records out
across a date range. Both become untestable the moment they read the wall clock
directly, so both take a ``Clock``.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Protocol

from evalmine.core.models import UTC, SchemaError, require_aware_utc


class Clock(Protocol):
    def now(self) -> datetime:
        """The current moment, timezone-aware and in UTC."""
        ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(timezone.utc)


class FixedClock:
    """A clock that only moves when the test moves it."""

    def __init__(self, moment: datetime) -> None:
        self._moment = require_aware_utc(moment, "moment")

    def now(self) -> datetime:
        return self._moment

    def advance(self, delta: timedelta) -> None:
        if delta < timedelta(0):
            raise SchemaError("a clock must not run backwards")
        self._moment += delta


__all__ = ["Clock", "SystemClock", "FixedClock", "UTC"]
