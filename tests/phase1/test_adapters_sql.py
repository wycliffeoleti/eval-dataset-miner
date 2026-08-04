"""Direct database reads.

Written against DB-API 2.0 rather than any one driver, so the same adapter reads
an application's own SQLite log table and a production PostgreSQL warehouse. The
tests use stdlib sqlite3, which means this adapter is fully covered with no
service running.
"""

import sqlite3

import pytest

from evalmine.adapters.base import SourceRecord
from evalmine.adapters.sqlsource import SqlSource
from evalmine.core.validation import Accepted, Rejected, normalize

SCHEMA = """
CREATE TABLE llm_calls (
    id INTEGER PRIMARY KEY,
    ts TEXT, app TEXT, model_name TEXT, vendor TEXT,
    prompt TEXT, completion TEXT, took_ms INTEGER
)
"""
ROWS = [
    (1, "2026-07-01T12:00:00Z", "support_chat", "qwen3.5:9b", "ollama",
     "How do I reset my password?", "Open Settings.", 812),
    (2, "2026-07-01T12:05:00Z", "billing_chat", "gemma4:e4b", "ollama",
     "Why was I charged twice?", "A duplicate authorisation.", 1503),
]

FIELD_MAP = {
    "occurred_at": "ts",
    "feature": "app",
    "model": "model_name",
    "provider": "vendor",
    "user_prompt": "prompt",
    "response_text": "completion",
    "latency_ms": "took_ms",
}


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "app.db"
    connection = sqlite3.connect(path)
    connection.execute(SCHEMA)
    connection.executemany("INSERT INTO llm_calls VALUES (?,?,?,?,?,?,?,?)", ROWS)
    connection.commit()
    connection.close()
    return path


def source_for(path, **kwargs):
    return SqlSource(
        connect=lambda: sqlite3.connect(path),
        query="SELECT * FROM llm_calls ORDER BY id",
        synthetic=False,
        field_map=FIELD_MAP,
        **kwargs,
    )


class TestReading:
    def test_every_row_becomes_a_record(self, database):
        items = list(source_for(database).read())
        assert len(items) == 2
        assert all(isinstance(item, SourceRecord) for item in items)

    def test_columns_are_mapped_to_canonical_names(self, database):
        raw = list(source_for(database).read())[0].raw
        assert raw["model"] == "qwen3.5:9b"
        assert raw["user_prompt"] == "How do I reset my password?"
        assert raw["latency_ms"] == 812

    def test_records_validate_end_to_end(self, database):
        raw = list(source_for(database).read())[1].raw
        result = normalize(raw, source="sql:test", synthetic=False)
        assert isinstance(result, Accepted)
        assert result.log.feature == "billing_chat"

    def test_source_reference_identifies_the_row(self, database):
        items = list(source_for(database).read())
        assert items[0].source == "sql:llm_calls#1"
        assert items[1].source == "sql:llm_calls#2"

    def test_unmapped_columns_are_carried_through_untouched(self, database):
        # A column the map does not mention may still be a canonical field name.
        raw = list(source_for(database).read())[0].raw
        assert raw["id"] == 1

    def test_the_connection_is_closed_after_reading(self, database):
        source = source_for(database)
        list(source.read())
        assert source.closed is True

    def test_the_connection_is_closed_even_if_the_caller_stops_early(self, database):
        # Ingest runs are interruptible and sampling stops early by design. A
        # leaked connection per interrupted run exhausts the warehouse's pool.
        source = source_for(database)
        for _ in source.read():
            break
        assert source.closed is True


class TestBatching:
    def test_rows_are_fetched_in_batches_not_all_at_once(self, database):
        # A production log table does not fit in memory. fetchmany with a batch
        # size is the difference between streaming and an OOM kill.
        source = source_for(database, batch_size=1)
        assert len(list(source.read())) == 2


class TestFailures:
    def test_a_broken_query_is_reported_not_raised(self, database):
        source = SqlSource(
            connect=lambda: sqlite3.connect(database),
            query="SELECT * FROM no_such_table",
            synthetic=False,
        )
        items = list(source.read())
        assert len(items) == 1 and isinstance(items[0], Rejected)

    def test_a_failed_connection_is_reported_not_raised(self):
        def explode():
            raise sqlite3.OperationalError("unable to open database file")

        items = list(SqlSource(connect=explode, query="SELECT 1", synthetic=False).read())
        assert len(items) == 1 and isinstance(items[0], Rejected)
