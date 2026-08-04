"""The curation service, the review store, and agreement."""

import os
from datetime import timedelta

import pytest

from evalmine.classify.models import Difficulty
from evalmine.clock import FixedClock
from evalmine.core.models import SchemaError
from evalmine.curation.agreement import agreement, throughput
from evalmine.curation.models import (
    AgreementReport,
    EditRequest,
    LabelSnapshot,
    Review,
    ReviewAction,
    review_id_for,
)
from evalmine.curation.service import CaseNotFound, CurationService
from evalmine.labeling.models import CaseStatus, ExpectedBehaviour
from evalmine.store.reviews_memory import MemoryReviewRepository

from .conftest import EMBEDDER, NOW, a_queue_item, make_case, populated

DSN = os.environ.get("EVALMINE_TEST_POSTGRES_DSN")


class TestAttribution:
    def test_a_review_must_name_its_reviewer(self):
        # There is no overload without one, so an unattributed review cannot be
        # written by accident.
        with pytest.raises(SchemaError):
            Review(review_id="r", case_id="c", reviewer="  ",
                   action=ReviewAction.APPROVE, at=NOW)

    def test_an_annotation_with_no_note_records_nothing(self):
        with pytest.raises(SchemaError):
            Review(review_id="r", case_id="c", reviewer="wycliffe",
                   action=ReviewAction.ANNOTATE, at=NOW)

    def test_an_edit_must_record_what_it_changed(self):
        with pytest.raises(SchemaError):
            Review(review_id="r", case_id="c", reviewer="wycliffe",
                   action=ReviewAction.EDIT, at=NOW)

    def test_a_naive_timestamp_is_rejected(self):
        from datetime import datetime

        with pytest.raises(SchemaError):
            Review(review_id="r", case_id="c", reviewer="w",
                   action=ReviewAction.APPROVE, at=datetime(2026, 8, 4))

    def test_replaying_the_same_action_is_not_a_second_review(self):
        # A double-clicked approve button must not look like two reviews.
        assert review_id_for("c", "w", NOW) == review_id_for("c", "w", NOW)
        assert review_id_for("c", "w", NOW) != review_id_for("c", "other", NOW)


class TestActions:
    def test_approving_accepts_the_case_and_clears_the_queue(self, service, cases):
        review = service.approve(make_case(0).case_id, reviewer="wycliffe")
        assert cases.get(make_case(0).case_id).status is CaseStatus.ACCEPTED
        assert not any(item.case_id == make_case(0).case_id for item in cases.review_queue())
        assert review.reviewer == "wycliffe"

    def test_rejecting_removes_the_case_from_the_dataset(self, service, cases):
        service.reject(make_case(1).case_id, reviewer="wycliffe", note="off topic")
        stored = cases.get(make_case(1).case_id)
        assert stored.status is CaseStatus.REJECTED
        # The eval runner only evaluates accepted cases, so this stops being run.
        assert stored not in cases.cases(status=CaseStatus.ACCEPTED)

    def test_editing_changes_the_labels_and_records_both_sides(self, service, cases):
        review = service.edit(
            make_case(2).case_id, reviewer="wycliffe",
            change=EditRequest(expected_quality=2,
                               expected_behaviour=ExpectedBehaviour.CLARIFY),
            note="the answer is not what was asked for",
        )
        stored = cases.get(make_case(2).case_id)
        assert stored.labels.expected_quality == 2
        assert stored.labels.expected_behaviour is ExpectedBehaviour.CLARIFY
        assert stored.status is CaseStatus.ACCEPTED
        assert review.before.expected_quality == 4
        assert review.after.expected_quality == 2
        assert review.changed is True

    def test_an_empty_edit_is_refused(self, service):
        with pytest.raises(SchemaError):
            service.edit(make_case(0).case_id, reviewer="w", change=EditRequest())

    def test_an_out_of_range_quality_is_refused(self):
        with pytest.raises(SchemaError):
            EditRequest(expected_quality=9)

    def test_annotating_leaves_the_case_in_the_queue(self, service, cases):
        # Leaving a comment is not deciding. Treating it as one would empty the
        # queue without anything having been settled.
        service.annotate(make_case(3).case_id, reviewer="wycliffe", note="ask the team")
        assert any(item.case_id == make_case(3).case_id for item in cases.review_queue())
        assert cases.get(make_case(3).case_id).status is CaseStatus.REVIEW

    def test_an_annotation_needs_a_note(self, service):
        with pytest.raises(SchemaError):
            service.annotate(make_case(0).case_id, reviewer="w", note="   ")

    def test_acting_on_an_unknown_case_is_an_error(self, service):
        with pytest.raises(CaseNotFound):
            service.approve("nope", reviewer="wycliffe")

    def test_every_action_leaves_an_attributed_record(self, service):
        service.approve(make_case(0).case_id, reviewer="ada")
        service.reject(make_case(1).case_id, reviewer="grace")
        history = service.history(make_case(0).case_id)
        assert history and history[0].reviewer == "ada"
        assert service.reviewers() == ["ada", "grace"]

    def test_history_is_ordered_oldest_first(self, cases, reviews):
        first = CurationService(cases, reviews, clock=FixedClock(NOW))
        second = CurationService(cases, reviews, clock=FixedClock(NOW + timedelta(hours=1)))
        first.annotate(make_case(0).case_id, reviewer="ada", note="looking")
        second.approve(make_case(0).case_id, reviewer="ada")
        history = first.history(make_case(0).case_id)
        assert [review.action for review in history] == [
            ReviewAction.ANNOTATE, ReviewAction.APPROVE
        ]


class TestQueue:
    def test_the_queue_carries_the_case_and_its_reason(self, service):
        entries = service.queue()
        assert entries
        assert entries[0].case.case_id == entries[0].item.case_id
        assert "disagreed" in entries[0].item.reason
        assert entries[0].item.run_scores == (5, 4, 2)

    def test_similar_cases_are_offered_for_context(self, service):
        # Two of the fixture prompts are about resetting a password and two
        # about invoices; a reviewer should see the neighbours.
        entries = service.queue()
        reset_entry = next(e for e in entries if "reset my password" in e.case.prompt)
        assert reset_entry.similar

    def test_a_case_is_never_its_own_neighbour(self, service):
        for entry in service.queue():
            assert all(other.case_id != entry.case.case_id for other in entry.similar)

    def test_neighbours_are_distinct(self, service):
        for entry in service.queue():
            ids = [other.case_id for other in entry.similar]
            assert len(ids) == len(set(ids))

    def test_context_can_be_skipped_for_speed(self, service):
        assert all(entry.similar == () for entry in service.queue(with_context=False))

    def test_without_an_embedder_there_is_no_context(self, cases, reviews):
        service = CurationService(cases, reviews, clock=FixedClock(NOW))
        assert all(entry.similar == () for entry in service.queue())

    def test_deciding_shrinks_the_queue(self, service):
        before = len(service.queue())
        service.approve(make_case(0).case_id, reviewer="ada")
        assert len(service.queue()) == before - 1

    def test_a_queue_entry_whose_case_vanished_is_skipped(self, cases, reviews):
        cases.enqueue_review(a_queue_item(99), at=NOW)
        service = CurationService(cases, reviews, clock=FixedClock(NOW))
        assert all(entry.case is not None for entry in service.queue())


class TestExplorer:
    def test_it_filters_by_status(self, service, cases):
        service.approve(make_case(0).case_id, reviewer="ada")
        assert len(service.explore(status=CaseStatus.ACCEPTED)) == 1

    def test_it_filters_by_difficulty(self, service):
        assert len(service.explore(difficulty=Difficulty.SIMPLE)) == 5
        assert service.explore(difficulty=Difficulty.ADVERSARIAL) == []

    def test_it_filters_by_cluster(self, service):
        assert len(service.explore(cluster_id=0)) == 3

    def test_it_filters_by_expected_quality(self, service):
        assert len(service.explore(min_quality=4)) == 5
        assert service.explore(min_quality=5) == []

    def test_the_limit_is_respected(self, service):
        assert len(service.explore(limit=2)) == 2


class TestAgreement:
    def two_reviewers(self, verdicts_a, verdicts_b):
        cases = populated(len(verdicts_a))
        reviews = MemoryReviewRepository()
        for index, (a, b) in enumerate(zip(verdicts_a, verdicts_b)):
            case_id = make_case(index).case_id
            for reviewer, action in (("ada", a), ("grace", b)):
                service = CurationService(
                    cases, reviews,
                    clock=FixedClock(NOW + timedelta(minutes=index * 2 + (reviewer == "grace"))),
                )
                getattr(service, action)(case_id, reviewer=reviewer)
        return reviews

    def test_perfect_disagreement_is_visible(self):
        reviews = self.two_reviewers(
            ["approve", "approve", "reject"], ["reject", "reject", "approve"]
        )
        report = agreement("ada", "grace", reviews.reviews())
        assert report.overlapping == 3
        assert report.raw_agreement == 0.0

    def test_kappa_is_reported_alongside_raw_agreement(self):
        reviews = self.two_reviewers(
            ["approve", "approve", "reject", "reject"],
            ["approve", "reject", "reject", "approve"],
        )
        report = agreement("ada", "grace", reviews.reviews())
        assert report.raw_agreement == 0.5
        assert report.cohen_kappa is not None

    def test_kappa_is_undefined_when_everyone_agrees_on_everything(self):
        # Not 1.0. Two reviewers who only ever approve have no variance for
        # chance correction to work against, and reporting a perfect score would
        # be exactly the false comfort the metric exists to puncture.
        reviews = self.two_reviewers(["approve"] * 4, ["approve"] * 4)
        report = agreement("ada", "grace", reviews.reviews())
        assert report.raw_agreement == 1.0
        assert report.cohen_kappa is None
        assert "no variance" in report.kappa_note

    def test_kappa_is_below_raw_agreement_when_verdicts_are_lopsided(self):
        # The number the metric exists for: mostly-approve reviewers look
        # aligned by percentage and are not.
        reviews = self.two_reviewers(
            ["approve"] * 8 + ["reject", "approve"],
            ["approve"] * 8 + ["approve", "reject"],
        )
        report = agreement("ada", "grace", reviews.reviews())
        assert report.raw_agreement == 0.8
        assert report.cohen_kappa is not None and report.cohen_kappa < report.raw_agreement

    def test_no_shared_cases_is_not_measurable(self):
        cases = populated(2)
        reviews = MemoryReviewRepository()
        CurationService(cases, reviews, clock=FixedClock(NOW)).approve(
            make_case(0).case_id, reviewer="ada"
        )
        CurationService(cases, reviews, clock=FixedClock(NOW)).approve(
            make_case(1).case_id, reviewer="grace"
        )
        report = agreement("ada", "grace", reviews.reviews())
        assert report.measurable is False
        assert report.raw_agreement is None

    def test_annotations_are_not_verdicts(self, cases, reviews):
        # Leaving a comment expresses no judgement two people could differ on.
        CurationService(cases, reviews, clock=FixedClock(NOW)).annotate(
            make_case(0).case_id, reviewer="ada", note="thinking"
        )
        CurationService(cases, reviews, clock=FixedClock(NOW)).annotate(
            make_case(0).case_id, reviewer="grace", note="also thinking"
        )
        assert agreement("ada", "grace", reviews.reviews()).measurable is False

    def test_a_reviewer_who_changed_their_mind_counts_once(self, cases, reviews):
        case_id = make_case(0).case_id
        CurationService(cases, reviews, clock=FixedClock(NOW)).reject(case_id, reviewer="ada")
        CurationService(cases, reviews, clock=FixedClock(NOW + timedelta(hours=1))).approve(
            case_id, reviewer="ada"
        )
        CurationService(cases, reviews, clock=FixedClock(NOW)).approve(
            case_id, reviewer="grace"
        )
        report = agreement("ada", "grace", reviews.reviews())
        # The later verdict is what ada decided.
        assert report.overlapping == 1 and report.raw_agreement == 1.0


class TestThroughput:
    def test_it_counts_per_reviewer_and_action(self, cases, reviews):
        service = CurationService(cases, reviews, clock=FixedClock(NOW))
        service.approve(make_case(0).case_id, reviewer="ada")
        service.reject(make_case(1).case_id, reviewer="ada")
        service.approve(make_case(2).case_id, reviewer="grace")
        rows = {row.reviewer: row for row in service.throughput()}
        assert rows["ada"].reviews == 2 and rows["grace"].reviews == 1
        assert dict(rows["ada"].by_action) == {"approve": 1, "reject": 1}

    def test_annotations_count_as_work_but_not_as_resolutions(self, cases, reviews):
        service = CurationService(cases, reviews, clock=FixedClock(NOW))
        service.annotate(make_case(0).case_id, reviewer="ada", note="hm")
        row = service.throughput()[0]
        assert row.reviews == 1 and row.resolved == 0

    def test_time_in_queue_is_measured(self, cases, reviews):
        # The fixture cases were created two hours before NOW.
        service = CurationService(cases, reviews, clock=FixedClock(NOW))
        service.approve(make_case(0).case_id, reviewer="ada")
        assert service.throughput()[0].median_seconds_to_review == 7200.0

    def test_the_busiest_reviewer_comes_first(self, cases, reviews):
        service = CurationService(cases, reviews, clock=FixedClock(NOW))
        service.approve(make_case(0).case_id, reviewer="quiet")
        service.approve(make_case(1).case_id, reviewer="busy")
        service.approve(make_case(2).case_id, reviewer="busy")
        assert service.throughput()[0].reviewer == "busy"

    def test_no_reviews_yields_no_rows(self, service):
        assert service.throughput() == ()


class TestReviewStoreContract:
    @pytest.fixture(
        params=[
            "memory",
            pytest.param(
                "postgres",
                marks=pytest.mark.skipif(
                    not DSN, reason="EVALMINE_TEST_POSTGRES_DSN is not set"
                ),
            ),
        ]
    )
    def store(self, request):
        if request.param == "memory":
            return MemoryReviewRepository()

        import psycopg

        from evalmine.store.evalcases_postgres import PostgresEvalCaseRepository
        from evalmine.store.postgres import PostgresLogRepository, apply_migrations
        from evalmine.store.reviews_postgres import PostgresReviewRepository
        from tests.phase3.conftest import make_log

        apply_migrations(DSN)
        with psycopg.connect(DSN, autocommit=True) as connection:
            connection.execute("TRUNCATE reviews")
            connection.execute("TRUNCATE eval_cases, review_queue CASCADE")
            connection.execute("TRUNCATE interaction_logs CASCADE")
        PostgresLogRepository(DSN).add_many(
            [make_log(index) for index in range(10)], first_seen_at=NOW
        )
        store = PostgresEvalCaseRepository(DSN)
        for index in range(5):
            store.add(make_case(index), embedding=None, embedder="")
        return PostgresReviewRepository(DSN)

    def a_review(self, index: int = 0, **overrides) -> Review:
        fields = dict(
            review_id=f"rev-{index}", case_id=make_case(index).case_id,
            reviewer="ada", action=ReviewAction.APPROVE, at=NOW, note="looks right",
        )
        fields.update(overrides)
        return Review(**fields)

    def test_a_review_round_trips(self, store):
        review = self.a_review(
            0, action=ReviewAction.EDIT,
            before=LabelSnapshot(4, "should_answer", 1, 0),
            after=LabelSnapshot(2, "should_clarify", 1, 0),
        )
        assert store.record(review) is True
        assert store.reviews(case_id=review.case_id) == [review]

    def test_recording_the_same_review_twice_is_a_no_op(self, store):
        assert store.record(self.a_review(1)) is True
        assert store.record(self.a_review(1)) is False
        assert store.count() == 1

    def test_reviews_filter_by_case_and_reviewer(self, store):
        store.record(self.a_review(0, review_id="a", reviewer="ada"))
        store.record(self.a_review(1, review_id="b", reviewer="grace"))
        assert len(store.reviews(reviewer="ada")) == 1
        assert len(store.reviews(case_id=make_case(1).case_id)) == 1

    def test_reviewers_are_listed(self, store):
        store.record(self.a_review(0, review_id="a", reviewer="grace"))
        store.record(self.a_review(1, review_id="b", reviewer="ada"))
        assert store.reviewers() == ["ada", "grace"]

    def test_reviews_come_back_oldest_first(self, store):
        store.record(self.a_review(0, review_id="late", at=NOW + timedelta(hours=1)))
        store.record(self.a_review(1, review_id="early", at=NOW))
        assert [r.review_id for r in store.reviews()] == ["early", "late"]

    def test_an_empty_store_lists_nothing(self, store):
        assert store.reviews() == [] and store.reviewers() == []
