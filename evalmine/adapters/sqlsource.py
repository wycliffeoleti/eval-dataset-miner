"""Direct database reads over DB-API 2.0.

Written against the standard interface rather than any one driver, so the same
adapter reads an application's own SQLite log table and a production PostgreSQL
warehouse. It also means the adapter is fully covered by tests with no service
running, using stdlib ``sqlite3``.

Rows are fetched in batches. A production log table does not fit in memory, and
``fetchall`` on one is the difference between a stream and an OOM kill.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Iterator, Mapping

from evalmine.adapters.base import ReadResult, SourceRecord, apply_field_map
from evalmine.core.validation import Rejected

_TABLE_IN_QUERY = re.compile(r"\bfrom\s+([A-Za-z_][A-Za-z0-9_.]*)", re.IGNORECASE)


class SqlSource:
    def __init__(
        self,
        *,
        connect: Callable[[], Any],
        query: str,
        synthetic: bool,
        field_map: Mapping[str, str] | None = None,
        params: tuple[Any, ...] = (),
        batch_size: int = 500,
        id_column: str = "id",
    ) -> None:
        self._connect = connect
        self._query = query
        self._synthetic = synthetic
        self._field_map = field_map
        self._params = params
        self._batch_size = batch_size
        self._id_column = id_column
        self._label = self._table_label(query)
        self.closed = False

    @property
    def synthetic(self) -> bool:
        return self._synthetic

    def read(self) -> Iterator[ReadResult]:
        try:
            connection = self._connect()
        except Exception as error:  # noqa: BLE001 - every driver raises its own type
            self.closed = True
            yield Rejected(reason=f"cannot connect: {error}", source=f"sql:{self._label}")
            return

        try:
            yield from self._rows(connection)
        finally:
            # A generator abandoned mid-iteration still runs this: ingest runs
            # are interruptible and sampling stops early by design, and a leaked
            # connection per interrupted run exhausts the warehouse's pool.
            self._close(connection)

    def _rows(self, connection: Any) -> Iterator[ReadResult]:
        try:
            cursor = connection.cursor()
            cursor.execute(self._query, self._params)
            columns = [description[0] for description in cursor.description]
        except Exception as error:  # noqa: BLE001
            yield Rejected(reason=f"query failed: {error}", source=f"sql:{self._label}")
            return

        position = 0
        while True:
            batch = cursor.fetchmany(self._batch_size)
            if not batch:
                return
            for row in batch:
                position += 1
                record = dict(zip(columns, row))
                identifier = record.get(self._id_column, position)
                yield SourceRecord(
                    raw=apply_field_map(record, self._field_map),
                    source=f"sql:{self._label}#{identifier}",
                )

    def _close(self, connection: Any) -> None:
        try:
            connection.close()
        except Exception:  # noqa: BLE001 - closing must never mask the read result
            pass
        self.closed = True

    @staticmethod
    def _table_label(query: str) -> str:
        match = _TABLE_IN_QUERY.search(query)
        return match.group(1) if match else "query"
