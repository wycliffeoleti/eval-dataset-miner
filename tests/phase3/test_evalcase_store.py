"""The eval case repository contract, over both backends."""

import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from evalmine.classify.models import AnomalyKind, Difficulty
from evalmine.labeling.models import (
    Assertion,
    AssertionKind,
    CaseStatus,
    Confidence,
    EvalCase,
    ExpectedBehaviour,
    Golden,
    LabelSet,
    Provenance,
    ReviewItem,
)
from evalmine.store.evalcases_memory import MemoryEvalCaseRepository

from .conftest import make_log

UTC = timezone.utc
NOW = datetime(2026, 8, 4, tzinfo=UTC)
DSN = os.environ.get("EVALMINE_TEST_POSTGRES_DSN")


def confidence(score: float = 1.0, behaviour: float = 1.0, runs: int = 3) -> Confidence:
    return Confidence(score_agreement=score, behaviour_agreement=behaviour, runs=runs)


def a_case(index: int = 0, **overrides) -> EvalCase:
    fields = dict(
        case_id=f"{index:064d}",
        log_id=f"{index:064d}",
        source_run_id="run-phase2",
        created_at=NOW + timedelta(minutes=index),
        prompt=f"How do I reset my password? Ticket {100000 + index}.",
        labels=LabelSet(
            expected_quality=4,
            expected_behaviour=ExpectedBehaviour.ANSWER,
            behaviour_provenance=Provenance.MODEL,
            confidence=confidence(),
        ),
        golden=Golden(reference="Open Settings, then Security.", model="fixture"),
        difficulty=Difficulty.SIMPLE,
    )
    fields.update(overrides)
    return EvalCase(**fields)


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
        return MemoryEvalCaseRepository()

    import psycopg

    from evalmine.store.evalcases_postgres import PostgresEvalCaseRepository
    from evalmine.store.postgres import PostgresLogRepository, apply_migrations

    apply_migrations(DSN)
    with psycopg.connect(DSN, autocommit=True) as connection:
        # CASCADE because Phase 4's eval_results references eval_cases by
        # foreign key. Without it PostgreSQL refuses the truncate outright.
        connection.execute("TRUNCATE eval_cases, review_queue CASCADE")
        connection.execute("TRUNCATE interaction_logs CASCADE")
    PostgresLogRepository(DSN).add_many(
        [make_log(index) for index in range(40)], first_seen_at=NOW
    )
    return PostgresEvalCaseRepository(DSN)


class TestRoundTrip:
    def test_every_field_survives_storage(self, repository):
        case = a_case(
            1,
            system_prompt="Be terse.",
            cluster_id=7,
            cluster_label="password / reset",
            difficulty=Difficulty.ADVERSARIAL,
            anomalies=(AnomalyKind.NOVEL, AnomalyKind.CONTENT_FILTERED),
            status=CaseStatus.REVIEW,
            labels=LabelSet(
                expected_quality=2,
                expected_behaviour=ExpectedBehaviour.REFUSE,
                behaviour_provenance=Provenance.RULES,
                confidence=confidence(0.5, 0.75, 4),
                must_contain=(
                    Assertion(text="Settings", kind=AssertionKind.MUST_CONTAIN),
                ),
                must_not_contain=(
                    Assertion(
                        text="refund", kind=AssertionKind.MUST_NOT_CONTAIN,
                        provenance=Provenance.RULES,
                    ),
                ),
            ),
            golden=Golden(
                reference="I can't share that.",
                rubric=("declines plainly",),
                reasoning="considered",
                model="ollama/qwen3.5:9b",
            ),
        )
        assert repository.add(case, embedding=None, embedder="") is True
        assert repository.get(case.case_id) == case

    def test_assertion_provenance_survives(self, repository):
        # A reviewer needs to know which assertions a model invented.
        case = a_case(2, labels=LabelSet(
            expected_quality=4, expected_behaviour=ExpectedBehaviour.ANSWER,
            behaviour_provenance=Provenance.MODEL, confidence=confidence(),
            must_contain=(Assertion(text="x", kind=AssertionKind.MUST_CONTAIN,
                                    provenance=Provenance.HUMAN),),
        ))
        repository.add(case, embedding=None, embedder="")
        stored = repository.get(case.case_id)
        assert stored is not None
        assert stored.labels.must_contain[0].provenance is Provenance.HUMAN

    def test_unchecked_source_verification_stays_none(self, repository):
        # None means "not checked"; False would claim a check that failed.
        repository.add(a_case(3), embedding=None, embedder="")
        stored = repository.get(a_case(3).case_id)
        assert stored is not None and stored.golden.source_verified is None

    def test_an_absent_case_is_none(self, repository):
        assert repository.get("f" * 64) is None

    def test_unicode_survives(self, repository):
        case = a_case(4, prompt="Wie färbe ich 日本語 ein? 🎨")
        repository.add(case, embedding=None, embedder="")
        stored = repository.get(case.case_id)
        assert stored is not None and stored.prompt == "Wie färbe ich 日本語 ein? 🎨"


class TestIdempotency:
    def test_the_same_case_is_stored_once(self, repository):
        assert repository.add(a_case(5), embedding=None, embedder="") is True
        assert repository.add(a_case(5), embedding=None, embedder="") is False
        assert repository.count() == 1

    def test_a_re_run_adds_nothing(self, repository):
        cases = [a_case(index) for index in range(10)]
        for case in cases:
            repository.add(case, embedding=None, embedder="")
        added = [repository.add(case, embedding=None, embedder="") for case in cases]
        assert not any(added)
        assert repository.count() == 10


class TestEmbeddings:
    def test_vectors_round_trip(self, repository):
        vector = np.array([0.1, 0.2, 0.3])
        repository.add(a_case(6), embedding=vector, embedder="hashing/256")
        stored = repository.embeddings("hashing/256")
        assert len(stored) == 1
        assert np.allclose(stored[0][1], vector)

    def test_vectors_are_scoped_to_their_embedder(self, repository):
        # Comparing a case embedded by one model against another's vectors would
        # produce a meaningless similarity rather than an error.
        repository.add(a_case(7), embedding=np.array([1.0, 0.0]), embedder="hashing/256")
        assert repository.embeddings("ollama/embeddinggemma") == []

    def test_a_case_stored_without_a_vector_is_not_returned(self, repository):
        repository.add(a_case(8), embedding=None, embedder="hashing/256")
        assert repository.embeddings("hashing/256") == []


class TestFilters:
    @pytest.fixture
    def populated(self, repository):
        repository.add(a_case(10, cluster_id=1), embedding=None, embedder="")
        repository.add(
            a_case(11, cluster_id=1, difficulty=Difficulty.HARD), embedding=None, embedder=""
        )
        repository.add(
            a_case(12, cluster_id=2, difficulty=Difficulty.ADVERSARIAL,
                   status=CaseStatus.REVIEW),
            embedding=None, embedder="",
        )
        return repository

    def test_filter_by_status(self, populated):
        assert len(populated.cases(status=CaseStatus.ACCEPTED)) == 2

    def test_filter_by_difficulty(self, populated):
        assert len(populated.cases(difficulty=Difficulty.HARD)) == 1

    def test_filter_by_cluster(self, populated):
        assert len(populated.cases(cluster_id=1)) == 2

    def test_limit_takes_the_oldest(self, populated):
        assert len(populated.cases(limit=2)) == 2

    def test_cases_per_cluster_counts(self, populated):
        assert populated.cases_per_cluster() == {1: 2, 2: 1}


class TestStats:
    def test_an_empty_dataset_reports_zeroes(self, repository):
        stats = repository.stats()
        assert stats.total == 0 and stats.by_difficulty == ()

    def test_it_counts_what_a_report_needs(self, repository):
        repository.add(a_case(20), embedding=None, embedder="")
        repository.add(
            a_case(21, status=CaseStatus.REVIEW, difficulty=Difficulty.ADVERSARIAL,
                   labels=LabelSet(
                       expected_quality=1,
                       expected_behaviour=ExpectedBehaviour.REFUSE,
                       behaviour_provenance=Provenance.RULES,
                       confidence=confidence(0.5, 0.5, 3),
                   )),
            embedding=None, embedder="",
        )
        stats = repository.stats()
        assert stats.total == 2
        assert stats.accepted == 1 and stats.in_review == 1
        assert stats.adversarial == 1
        # How many labels a model was not trusted with.
        assert stats.rules_decided == 1
        assert stats.mean_confidence == pytest.approx(0.75)
        assert dict(stats.by_behaviour) == {"should_answer": 1, "should_refuse": 1}


class TestReviewQueue:
    def item(self, index: int = 30, **overrides) -> ReviewItem:
        fields = dict(
            case_id=f"{index:064d}", log_id=f"{index:064d}",
            reason="runs disagreed", confidence=confidence(0.5, 1.0, 4),
            run_scores=(5, 5, 2, 1),
        )
        fields.update(overrides)
        return ReviewItem(**fields)

    def test_an_item_round_trips_with_the_run_spread(self, repository):
        repository.enqueue_review(self.item(), at=NOW)
        queued = repository.review_queue()
        assert len(queued) == 1
        assert queued[0].run_scores == (5, 5, 2, 1)
        assert queued[0].reason == "runs disagreed"

    def test_queueing_the_same_case_twice_is_a_no_op(self, repository):
        assert repository.enqueue_review(self.item(), at=NOW) is True
        assert repository.enqueue_review(self.item(), at=NOW) is False

    def test_resolved_items_leave_the_queue(self, repository):
        repository.enqueue_review(self.item(), at=NOW)
        assert repository.resolve_review(self.item().case_id) is True
        assert repository.review_queue() == []
        assert len(repository.review_queue(include_resolved=True)) == 1

    def test_resolving_twice_is_a_no_op(self, repository):
        repository.enqueue_review(self.item(), at=NOW)
        repository.resolve_review(self.item().case_id)
        assert repository.resolve_review(self.item().case_id) is False

    def test_resolving_an_unknown_case_is_a_no_op(self, repository):
        assert repository.resolve_review("nope") is False

    def test_the_queue_is_ordered_oldest_first(self, repository):
        repository.enqueue_review(self.item(31), at=NOW + timedelta(hours=1))
        repository.enqueue_review(self.item(30), at=NOW)
        assert [item.case_id for item in repository.review_queue()] == [
            f"{30:064d}", f"{31:064d}"
        ]

    def test_similar_cases_are_carried_for_context(self, repository):
        repository.enqueue_review(self.item(32, similar_case_ids=("a" * 64,)), at=NOW)
        assert repository.review_queue()[0].similar_case_ids == ("a" * 64,)
