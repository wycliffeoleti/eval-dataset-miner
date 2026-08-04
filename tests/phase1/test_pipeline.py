"""The ingest pipeline: source -> validate -> redact -> dedup -> store."""

import json
from datetime import datetime, timedelta, timezone

import pytest

from evalmine.adapters.jsonl import JsonlSource
from evalmine.clock import FixedClock
from evalmine.core.validation import Rejected
from evalmine.pipeline.ingest import IngestPipeline, IngestReport
from evalmine.store.memory import MemoryLogRepository

UTC = timezone.utc
NOW = datetime(2026, 8, 1, 3, 0, tzinfo=UTC)


def record(index: int, **overrides) -> dict:
    entry = {
        "occurred_at": "2026-07-01T12:00:00Z",
        "feature": "support_chat",
        "model": "qwen3.5:9b",
        "provider": "ollama",
        "user_prompt": f"question {index}",
        "response_text": f"answer {index}",
        "latency_ms": 500,
    }
    entry.update(overrides)
    return entry


def write(path, *records) -> "JsonlSource":
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return path


@pytest.fixture
def repository() -> MemoryLogRepository:
    return MemoryLogRepository()


@pytest.fixture
def pipeline(repository) -> IngestPipeline:
    return IngestPipeline(repository, clock=FixedClock(NOW))


class TestHappyPath:
    def test_records_reach_the_store(self, tmp_path, pipeline, repository):
        path = write(tmp_path / "a.jsonl", record(1), record(2), record(3))
        report = pipeline.ingest(JsonlSource(path, synthetic=True))
        assert report.read == 3
        assert report.stored == 3
        assert repository.count() == 3

    def test_the_clock_supplies_first_seen_at(self, tmp_path, pipeline, repository):
        path = write(tmp_path / "a.jsonl", record(1))
        pipeline.ingest(JsonlSource(path, synthetic=True))
        assert repository.query()[0].first_seen_at == NOW

    def test_the_source_declaration_reaches_the_stored_record(self, tmp_path, repository):
        path = write(tmp_path / "a.jsonl", record(1))
        IngestPipeline(repository, clock=FixedClock(NOW)).ingest(
            JsonlSource(path, synthetic=False)
        )
        assert repository.query()[0].log.synthetic is False

    def test_several_sources_aggregate_into_one_report(self, tmp_path, pipeline, repository):
        first = write(tmp_path / "a.jsonl", record(1), record(2))
        second = write(tmp_path / "b.jsonl", record(3))
        report = pipeline.ingest_all(
            [JsonlSource(first, synthetic=True), JsonlSource(second, synthetic=True)]
        )
        assert (report.read, report.stored) == (3, 3)
        assert repository.count() == 3

    def test_a_large_input_is_written_in_batches(self, tmp_path, repository):
        path = write(tmp_path / "a.jsonl", *(record(index) for index in range(1200)))
        pipeline = IngestPipeline(repository, clock=FixedClock(NOW), batch_size=100)
        report = pipeline.ingest(JsonlSource(path, synthetic=True))
        assert report.stored == 1200
        assert repository.count() == 1200


class TestDeduplication:
    def test_re_ingesting_the_same_file_stores_nothing_new(self, tmp_path, pipeline, repository):
        path = write(tmp_path / "a.jsonl", record(1), record(2), record(3))
        pipeline.ingest(JsonlSource(path, synthetic=True))
        again = pipeline.ingest(JsonlSource(path, synthetic=True))
        assert (again.read, again.stored, again.duplicates) == (3, 0, 3)
        assert repository.count() == 3

    def test_duplicates_within_one_run_are_collapsed(self, tmp_path, pipeline, repository):
        path = write(tmp_path / "a.jsonl", record(1), record(1), record(2))
        report = pipeline.ingest(JsonlSource(path, synthetic=True))
        assert (report.stored, report.duplicates) == (2, 1)

    def test_the_same_interaction_from_two_formats_is_stored_once(
        self, tmp_path, pipeline, repository
    ):
        # The same call logged by both the JSON exporter and the tracer is one
        # interaction, not two. Identity is the content, not the file it came in.
        first = write(tmp_path / "a.jsonl", record(1))
        second = write(tmp_path / "b.jsonl", record(1, latency_ms=999, session_id="other"))
        report = pipeline.ingest_all(
            [JsonlSource(first, synthetic=True), JsonlSource(second, synthetic=True)]
        )
        assert (report.stored, report.duplicates) == (1, 1)


class TestRedaction:
    def test_pii_never_reaches_the_store(self, tmp_path, pipeline, repository):
        path = write(
            tmp_path / "a.jsonl",
            record(1, user_prompt="my address is alice@example.com"),
            record(2, response_text="I sent it to 192.168.1.7"),
        )
        pipeline.ingest(JsonlSource(path, synthetic=True))
        stored = repository.query()
        blob = " ".join(item.log.user_prompt + item.log.response_text for item in stored)
        assert "alice@example.com" not in blob
        assert "192.168.1.7" not in blob
        assert "[REDACTED:email]" in blob

    def test_every_stored_record_carries_a_redaction_report(self, tmp_path, pipeline, repository):
        path = write(tmp_path / "a.jsonl", record(1), record(2, user_prompt="a@b.com asked"))
        pipeline.ingest(JsonlSource(path, synthetic=True))
        assert all(item.log.redaction is not None for item in repository.query())

    def test_the_report_counts_hits_and_affected_records(self, tmp_path, pipeline):
        path = write(
            tmp_path / "a.jsonl",
            record(1, user_prompt="a@b.com and c@d.com wrote"),
            record(2),
        )
        report = pipeline.ingest(JsonlSource(path, synthetic=True))
        assert report.redaction_hits == 2
        assert report.records_redacted == 1


class TestRejections:
    def test_a_malformed_line_is_counted_and_the_rest_still_land(self, tmp_path, pipeline, repository):
        path = tmp_path / "a.jsonl"
        path.write_text(json.dumps(record(1)) + "\n{ broken\n" + json.dumps(record(2)) + "\n")
        report = pipeline.ingest(JsonlSource(path, synthetic=True))
        assert (report.rejected, report.stored) == (1, 2)
        assert repository.count() == 2

    def test_a_schema_violation_is_counted(self, tmp_path, pipeline, repository):
        path = write(tmp_path / "a.jsonl", record(1), record(2, model=None))
        report = pipeline.ingest(JsonlSource(path, synthetic=True))
        assert (report.rejected, report.stored) == (1, 1)

    def test_rejections_are_sampled_for_triage_not_all_kept(self, tmp_path, repository):
        # A run over a broken exporter can reject millions. Keeping every reason
        # object turns a report into an OOM.
        path = tmp_path / "a.jsonl"
        path.write_text("{ broken\n" * 500)
        pipeline = IngestPipeline(repository, clock=FixedClock(NOW), keep_rejections=10)
        report = pipeline.ingest(JsonlSource(path, synthetic=True))
        assert report.rejected == 500
        assert len(report.rejections) == 10
        assert all(isinstance(item, Rejected) for item in report.rejections)

    def test_an_unreadable_source_is_a_rejection_not_a_crash(self, tmp_path, pipeline):
        report = pipeline.ingest(JsonlSource(tmp_path / "absent.jsonl", synthetic=True))
        assert report.rejected == 1
        assert report.stored == 0

    def test_a_rejection_does_not_leak_record_text_into_the_report(self, tmp_path, pipeline):
        path = tmp_path / "a.jsonl"
        path.write_text('{"user_prompt": "card 4111111111111111"\n')
        report = pipeline.ingest(JsonlSource(path, synthetic=True))
        assert "4111" not in repr(report)


class TestReport:
    def test_counts_reconcile(self, tmp_path, pipeline):
        path = tmp_path / "a.jsonl"
        path.write_text(
            json.dumps(record(1)) + "\n"
            + json.dumps(record(1)) + "\n"
            + "{ broken\n"
            + json.dumps(record(2)) + "\n"
        )
        report = pipeline.ingest(JsonlSource(path, synthetic=True))
        assert report.read == 4
        assert report.rejected + report.stored + report.duplicates == report.read

    def test_reports_add_together(self):
        first = IngestReport(read=3, rejected=1, stored=2, duplicates=0, redaction_hits=1,
                             records_redacted=1)
        second = IngestReport(read=2, rejected=0, stored=1, duplicates=1, redaction_hits=0,
                              records_redacted=0)
        total = first + second
        assert (total.read, total.rejected, total.stored, total.duplicates) == (5, 1, 3, 1)
        assert total.redaction_hits == 1

    def test_summary_is_human_readable(self, tmp_path, pipeline):
        path = write(tmp_path / "a.jsonl", record(1))
        summary = pipeline.ingest(JsonlSource(path, synthetic=True)).summary()
        assert "stored" in summary and "1" in summary

    def test_an_empty_source_reports_zeroes(self, tmp_path, pipeline):
        path = tmp_path / "a.jsonl"
        path.write_text("")
        report = pipeline.ingest(JsonlSource(path, synthetic=True))
        assert (report.read, report.stored, report.rejected) == (0, 0, 0)


class TestFreshness:
    def test_re_ingest_does_not_move_first_seen_at(self, tmp_path, repository):
        # Corpus freshness is measured from first_seen_at. If a nightly re-run
        # over unchanged files refreshed it, every record would look new forever.
        path = write(tmp_path / "a.jsonl", record(1))
        IngestPipeline(repository, clock=FixedClock(NOW)).ingest(JsonlSource(path, synthetic=True))
        later = FixedClock(NOW + timedelta(days=30))
        IngestPipeline(repository, clock=later).ingest(JsonlSource(path, synthetic=True))
        assert repository.query()[0].first_seen_at == NOW
