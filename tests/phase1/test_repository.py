"""The repository contract.

Every test body here runs against both implementations. That is the whole point:
an in-memory store that agrees with PostgreSQL only because it was never checked
against it is worth nothing. The PostgreSQL half is skipped unless
``EVALMINE_TEST_POSTGRES_DSN`` names a reachable database, so the default run
needs no services.
"""

import os
from datetime import datetime, timedelta, timezone

import pytest

from evalmine.core.models import (
    CallStatus,
    FeedbackSignal,
    InteractionLog,
    RedactionHit,
    RedactionReport,
    RequestParams,
    Thumbs,
    TokenUsage,
)
from evalmine.store.base import UnredactedRecord
from evalmine.store.memory import MemoryLogRepository

UTC = timezone.utc
INGESTED_AT = datetime(2026, 8, 1, 3, 0, tzinfo=UTC)
DSN = os.environ.get("EVALMINE_TEST_POSTGRES_DSN")


@pytest.fixture(
    params=[
        "memory",
        pytest.param(
            "postgres",
            marks=pytest.mark.skipif(not DSN, reason="EVALMINE_TEST_POSTGRES_DSN is not set"),
        ),
    ]
)
def repository(request):
    if request.param == "memory":
        return MemoryLogRepository()

    import psycopg

    from evalmine.store.postgres import PostgresLogRepository, apply_migrations

    apply_migrations(DSN)
    with psycopg.connect(DSN, autocommit=True) as connection:
        # CASCADE because Phase 2's annotations table references this one by
        # foreign key. Without it PostgreSQL refuses the truncate outright.
        connection.execute("TRUNCATE interaction_logs CASCADE")
    return PostgresLogRepository(DSN)


def clean_report(*hits: RedactionHit) -> RedactionReport:
    return RedactionReport(policy_id="default/1", hits=hits)


def make_log(*, log_id: str = "a" * 64, redacted: bool = True, **overrides) -> InteractionLog:
    fields = dict(
        log_id=log_id,
        occurred_at=datetime(2026, 7, 1, 12, 0, tzinfo=UTC),
        feature="support_chat",
        model="qwen3.5:9b",
        provider="ollama",
        user_prompt="How do I reset my password?",
        response_text="Open Settings.",
        status=CallStatus.OK,
        latency_ms=812,
        tokens=TokenUsage(prompt=41, completion=17),
        synthetic=True,
        redaction=clean_report() if redacted else None,
    )
    fields.update(overrides)
    return InteractionLog(**fields)


class TestTheUnredactedRefusal:
    def test_an_unredacted_log_cannot_be_stored(self, repository):
        with pytest.raises(UnredactedRecord):
            repository.add(make_log(redacted=False), first_seen_at=INGESTED_AT)
        assert repository.count() == 0

    def test_a_clean_report_is_enough(self, repository):
        # "Redacted, found nothing" is a report. "Never redacted" is not.
        assert repository.add(make_log(), first_seen_at=INGESTED_AT) is True

    def test_add_many_refuses_the_whole_batch(self, repository):
        # All-or-nothing: a partially applied batch leaves the caller unable to
        # say which records made it, and a retry would then be unsafe.
        batch = [make_log(log_id="a" * 64), make_log(log_id="b" * 64, redacted=False)]
        with pytest.raises(UnredactedRecord):
            repository.add_many(batch, first_seen_at=INGESTED_AT)
        assert repository.count() == 0


class TestDeduplication:
    def test_the_same_id_is_stored_once(self, repository):
        assert repository.add(make_log(), first_seen_at=INGESTED_AT) is True
        assert repository.add(make_log(), first_seen_at=INGESTED_AT) is False
        assert repository.count() == 1

    def test_add_many_reports_stored_and_duplicate_counts(self, repository):
        logs = [make_log(log_id="a" * 64), make_log(log_id="b" * 64), make_log(log_id="a" * 64)]
        result = repository.add_many(logs, first_seen_at=INGESTED_AT)
        assert (result.stored, result.duplicates, result.seen) == (2, 1, 3)
        assert repository.count() == 2

    def test_first_write_wins_on_first_seen_at(self, repository):
        # Re-ingesting an unchanged source must not move first_seen_at, or
        # corpus freshness resets to 100% every night and stops meaning anything.
        repository.add(make_log(), first_seen_at=INGESTED_AT)
        repository.add(make_log(), first_seen_at=INGESTED_AT + timedelta(days=1))
        stored = repository.get("a" * 64)
        assert stored is not None and stored.first_seen_at == INGESTED_AT

    def test_a_re_ingest_of_an_identical_batch_stores_nothing_new(self, repository):
        batch = [make_log(log_id=str(index).zfill(64)) for index in range(20)]
        repository.add_many(batch, first_seen_at=INGESTED_AT)
        again = repository.add_many(batch, first_seen_at=INGESTED_AT + timedelta(days=1))
        assert (again.stored, again.duplicates) == (0, 20)
        assert repository.count() == 20


class TestRoundTrip:
    def test_every_field_survives_storage(self, repository):
        log = make_log(
            system_prompt="Be terse.",
            params=RequestParams(temperature=0.2, top_p=0.9, max_tokens=512),
            feedback=FeedbackSignal(
                thumbs=Thumbs.DOWN, edited=True, retry_of="c" * 64, regenerations=2
            ),
            session_id="s-42",
            environment="staging",
            source="jsonl:/logs/a.jsonl#7",
            finish_reason="stop",
            synthetic=False,
            redaction=clean_report(
                RedactionHit(field="user_prompt", rule="email", count=2),
                RedactionHit(field="response_text", rule="ipv4", count=1),
            ),
        )
        repository.add(log, first_seen_at=INGESTED_AT)
        stored = repository.get(log.log_id)
        assert stored is not None
        assert stored.log == log
        assert stored.first_seen_at == INGESTED_AT

    def test_a_failed_call_with_no_response_round_trips(self, repository):
        log = make_log(
            response_text="",
            status=CallStatus.CONTENT_FILTERED,
            tokens=TokenUsage(prompt=12, completion=0),
        )
        repository.add(log, first_seen_at=INGESTED_AT)
        stored = repository.get(log.log_id)
        assert stored is not None and stored.log.response_text == ""

    def test_timestamps_come_back_in_utc(self, repository):
        berlin = timezone(timedelta(hours=2))
        log = make_log(occurred_at=datetime(2026, 7, 1, 14, 0, tzinfo=berlin))
        repository.add(log, first_seen_at=INGESTED_AT)
        stored = repository.get(log.log_id)
        assert stored is not None
        assert stored.log.occurred_at == datetime(2026, 7, 1, 12, 0, tzinfo=UTC)

    def test_an_absent_id_is_none_not_an_error(self, repository):
        assert repository.get("f" * 64) is None

    def test_unicode_survives_storage(self, repository):
        log = make_log(user_prompt="Wie färbe ich 日本語 ein? 🎨")
        repository.add(log, first_seen_at=INGESTED_AT)
        stored = repository.get(log.log_id)
        assert stored is not None and stored.log.user_prompt == "Wie färbe ich 日本語 ein? 🎨"


def populate(repository) -> None:
    base = datetime(2026, 7, 1, tzinfo=UTC)
    specs = [
        ("support_chat", "qwen3.5:9b", CallStatus.OK, True),
        ("support_chat", "qwen3.5:9b", CallStatus.ERROR, True),
        ("support_chat", "gemma4:e4b", CallStatus.OK, True),
        ("billing_chat", "qwen3.5:9b", CallStatus.OK, False),
        ("billing_chat", "gemma4:e4b", CallStatus.TIMEOUT, True),
    ]
    for index, (feature, model, status, synthetic) in enumerate(specs):
        repository.add(
            make_log(
                log_id=str(index).zfill(64),
                occurred_at=base + timedelta(hours=index),
                feature=feature,
                model=model,
                status=status,
                synthetic=synthetic,
                response_text="Open Settings." if status is CallStatus.OK else "",
            ),
            first_seen_at=INGESTED_AT,
        )


class TestQuery:
    def test_everything_by_default_oldest_first(self, repository):
        populate(repository)
        results = repository.query()
        assert len(results) == 5
        assert [item.log.log_id for item in results] == sorted(
            item.log.log_id for item in results
        )

    @pytest.mark.parametrize(
        "filters,expected",
        [
            ({"feature": "support_chat"}, 3),
            ({"model": "gemma4:e4b"}, 2),
            ({"status": CallStatus.OK}, 3),
            ({"synthetic": False}, 1),
            ({"synthetic": True}, 4),
            ({"feature": "support_chat", "model": "qwen3.5:9b"}, 2),
            ({"feature": "nothing_here"}, 0),
        ],
    )
    def test_filters_combine(self, repository, filters, expected):
        populate(repository)
        assert len(repository.query(**filters)) == expected

    def test_time_window_is_half_open(self, repository):
        # Half-open so consecutive nightly windows tile the timeline without
        # double-counting the record on the boundary.
        populate(repository)
        base = datetime(2026, 7, 1, tzinfo=UTC)
        results = repository.query(since=base + timedelta(hours=1), until=base + timedelta(hours=3))
        assert len(results) == 2

    def test_limit_takes_the_oldest(self, repository):
        populate(repository)
        results = repository.query(limit=2)
        assert len(results) == 2
        assert results[0].log.occurred_at == datetime(2026, 7, 1, tzinfo=UTC)

    def test_an_empty_store_returns_an_empty_list(self, repository):
        assert repository.query() == []


class TestStats:
    def test_an_empty_store_reports_zeroes_not_an_error(self, repository):
        stats = repository.stats()
        assert stats.total == 0
        assert stats.earliest is None
        assert stats.by_feature == ()

    def test_totals_and_segments(self, repository):
        populate(repository)
        stats = repository.stats()
        assert stats.total == 5
        assert stats.synthetic == 4
        assert stats.by_feature == (("support_chat", 3), ("billing_chat", 2))
        assert dict(stats.by_status) == {"ok": 3, "error": 1, "timeout": 1}

    def test_time_range_spans_the_corpus(self, repository):
        populate(repository)
        stats = repository.stats()
        assert stats.earliest == datetime(2026, 7, 1, tzinfo=UTC)
        assert stats.latest == datetime(2026, 7, 1, 4, 0, tzinfo=UTC)

    def test_redaction_hits_are_summed_across_the_corpus(self, repository):
        repository.add(
            make_log(
                log_id="a" * 64,
                redaction=clean_report(
                    RedactionHit(field="user_prompt", rule="email", count=2),
                    RedactionHit(field="response_text", rule="ipv4", count=1),
                ),
            ),
            first_seen_at=INGESTED_AT,
        )
        repository.add(
            make_log(
                log_id="b" * 64,
                redaction=clean_report(RedactionHit(field="user_prompt", rule="email", count=4)),
            ),
            first_seen_at=INGESTED_AT,
        )
        assert repository.stats().redaction_hits == 7

    def test_ties_are_ordered_by_name_so_the_two_stores_agree(self, repository):
        # PostgreSQL returns groups in whatever order it likes. Without an
        # explicit tie-break the two stores would report different orderings for
        # the same corpus and the contract would be a lie.
        for index, model in enumerate(("qwen3.5:9b", "gemma4:e4b", "phi4-mini")):
            repository.add(
                make_log(log_id=str(index).zfill(64), model=model), first_seen_at=INGESTED_AT
            )
        assert repository.stats().by_model == (
            ("gemma4:e4b", 1),
            ("phi4-mini", 1),
            ("qwen3.5:9b", 1),
        )
