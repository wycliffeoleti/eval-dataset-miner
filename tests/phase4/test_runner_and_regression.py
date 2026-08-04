"""The runner, the regression detector, and growth tracking."""

import os
from datetime import datetime, timedelta, timezone

import pytest

from evalmine.classify.models import Difficulty
from evalmine.clock import FixedClock
from evalmine.evaluate.growth import growth
from evalmine.evaluate.models import EvalResult, EvalRun, Verdict
from evalmine.evaluate.regression import compare
from evalmine.evaluate.runner import EvalRunner, build_report
from evalmine.evaluate.target import FixtureTarget
from evalmine.judge.fixture import FixtureJudge
from evalmine.labeling.models import CaseStatus
from evalmine.store.evalcases_memory import MemoryEvalCaseRepository
from evalmine.store.evalruns import EvalRunNotFound
from evalmine.store.evalruns_memory import MemoryEvalRunRepository

from .conftest import NOW, make_case, refusal_case, rubric_case

UTC = timezone.utc
DSN = os.environ.get("EVALMINE_TEST_POSTGRES_DSN")


def a_dataset(cases_store, count: int = 8):
    """Assertion-bearing cases, one refusal case, one rubric-only case."""
    stored = []
    for index in range(count):
        case = make_case(index)
        cases_store.add(case, embedding=None, embedder="")
        stored.append(case)
    for extra in (refusal_case(), rubric_case()):
        cases_store.add(extra, embedding=None, embedder="")
        stored.append(extra)
    return stored


@pytest.fixture
def cases():
    return MemoryEvalCaseRepository()


@pytest.fixture
def runs():
    return MemoryEvalRunRepository()


def runner_for(cases, runs, quality="good", judge=None, at=NOW):
    return EvalRunner(
        cases, runs, target=FixtureTarget(quality), judge=judge, clock=FixedClock(at)
    )


class TestRunner:
    def test_every_accepted_case_is_evaluated(self, cases, runs):
        dataset = a_dataset(cases)
        outcome = runner_for(cases, runs).run()
        assert outcome.report.total == len(dataset)
        assert len(runs.results(outcome.report.run.run_id)) == len(dataset)

    def test_review_cases_are_not_evaluated(self, cases, runs):
        # A case a reviewer has not trusted must not move the pass rate; the
        # number should change when the model changes, not when someone edits a
        # label.
        a_dataset(cases, count=4)
        cases.add(make_case(500, status=CaseStatus.REVIEW), embedding=None, embedder="")
        outcome = runner_for(cases, runs).run()
        assert outcome.report.total == 6

    def test_a_good_target_passes_the_assertion_cases(self, cases, runs):
        a_dataset(cases)
        report = runner_for(cases, runs).run().report
        assert report.failed == 0
        assert report.passed > 0

    def test_a_poor_target_fails_them(self, cases, runs):
        a_dataset(cases)
        report = runner_for(cases, runs, "poor").run().report
        assert report.failed > 0

    def test_the_rubric_case_is_indeterminate_not_a_pass(self, cases, runs):
        a_dataset(cases)
        report = runner_for(cases, runs).run().report
        assert report.indeterminate == 1
        assert report.determinable == report.total - 1

    def test_the_pass_rate_excludes_indeterminate_cases(self, cases, runs):
        a_dataset(cases)
        report = runner_for(cases, runs).run().report
        assert report.pass_rate == report.passed / report.determinable
        assert report.pass_rate == 1.0

    def test_a_failing_case_names_the_assertion(self, cases, runs):
        a_dataset(cases, count=2)
        outcome = runner_for(cases, runs, "poor").run()
        failed = [r for r in outcome.results if r.verdict is Verdict.FAIL]
        assert failed
        assert any("missing required text" in r.failure_detail for r in failed)

    def test_the_run_records_the_target(self, cases, runs):
        a_dataset(cases, count=2)
        report = runner_for(cases, runs, "poor").run().report
        assert report.run.target == "fixture/poor"

    def test_a_judge_adds_a_quality_dimension_without_gating(self, cases, runs):
        a_dataset(cases, count=3)
        report = runner_for(cases, runs, judge=FixtureJudge()).run().report
        assert report.mean_quality is not None
        assert report.failed == 0

    def test_running_an_empty_dataset_still_records_a_run(self, cases, runs):
        outcome = runner_for(cases, runs).run()
        assert outcome.report.total == 0
        assert runs.get_run(outcome.report.run.run_id) is not None
        assert outcome.report.pass_rate is None

    def test_a_target_failure_fails_the_case(self, cases, runs):
        # Not indeterminate: the dataset is fine, the model did not answer.
        class DeadTarget:
            target_id = "dead"

            def respond(self, case):
                from evalmine.evaluate.target import TargetFailure

                return TargetFailure(case_id=case.case_id, reason="unreachable")

        a_dataset(cases, count=3)
        outcome = EvalRunner(
            cases, runs, target=DeadTarget(), clock=FixedClock(NOW)
        ).run()
        assert outcome.report.failed == outcome.report.total
        assert outcome.report.target_failures == outcome.report.total

    def test_breakdowns_reconcile_with_the_total(self, cases, runs):
        a_dataset(cases)
        report = runner_for(cases, runs, "refusing").run().report
        assert sum(row.total for row in report.by_difficulty) == report.total
        assert sum(row.total for row in report.by_cluster) == report.total

    def test_breakdowns_put_the_worst_slice_first(self, cases, runs):
        a_dataset(cases)
        report = runner_for(cases, runs, "refusing").run().report
        rates = [row.pass_rate for row in report.by_difficulty if row.pass_rate is not None]
        assert rates == sorted(rates)

    def test_the_same_target_twice_gives_identical_verdicts(self, cases, runs):
        # The property the whole regression story rests on.
        a_dataset(cases)
        first = runner_for(cases, runs).run()
        second = runner_for(cases, runs).run()
        assert [(r.case_id, r.verdict) for r in first.results] == [
            (r.case_id, r.verdict) for r in second.results
        ]


class TestRegression:
    def outcomes(self, cases, runs, first="good", second="poor"):
        a_dataset(cases)
        before = runner_for(cases, runs, first, at=NOW).run()
        after = runner_for(cases, runs, second, at=NOW + timedelta(hours=1)).run()
        return before, after

    def test_the_same_target_twice_reports_zero_regressions(self, cases, runs):
        # If this ever fails, every regression the tool reports is noise.
        before, after = self.outcomes(cases, runs, "good", "good")
        report = compare(after.report.run, after.results, before.report.run, before.results)
        assert report.new_failures == ()
        assert report.new_passes == ()
        assert report.has_regressions is False
        assert report.unchanged == report.compared

    def test_a_worse_target_produces_new_failures(self, cases, runs):
        before, after = self.outcomes(cases, runs, "good", "poor")
        report = compare(after.report.run, after.results, before.report.run, before.results)
        assert report.new_failures
        assert report.has_regressions is True

    def test_a_better_target_produces_new_passes(self, cases, runs):
        before, after = self.outcomes(cases, runs, "poor", "good")
        report = compare(after.report.run, after.results, before.report.run, before.results)
        assert report.new_passes
        assert report.has_regressions is False

    def test_movement_in_both_directions_is_reported(self, cases, runs):
        # The realistic case, and the one a single pass-rate number hides
        # entirely: some things fixed, others broken.
        before, after = self.outcomes(cases, runs, "compliant", "refusing")
        report = compare(after.report.run, after.results, before.report.run, before.results)
        assert report.new_passes and report.new_failures

    def test_a_new_failure_carries_its_reason(self, cases, runs):
        before, after = self.outcomes(cases, runs, "good", "poor")
        report = compare(after.report.run, after.results, before.report.run, before.results)
        assert any(change.detail for change in report.new_failures)

    def test_cases_in_only_one_run_are_not_counted_as_changes(self, cases, runs):
        # The dataset grows between runs by design. A new case that fails has
        # not regressed -- it was never passing.
        a_dataset(cases, count=3)
        before = runner_for(cases, runs, "good", at=NOW).run()
        cases.add(make_case(600), embedding=None, embedder="")
        after = runner_for(cases, runs, "good", at=NOW + timedelta(hours=1)).run()
        report = compare(after.report.run, after.results, before.report.run, before.results)
        assert report.only_in_run
        assert report.new_failures == ()

    def test_category_shifts_are_reported(self, cases, runs):
        before, after = self.outcomes(cases, runs, "good", "poor")
        report = compare(after.report.run, after.results, before.report.run, before.results)
        assert report.category_shifts
        # Largest drop first: the thing most worth looking at.
        assert report.category_shifts[0].delta <= report.category_shifts[-1].delta

    def test_score_changes_below_the_threshold_are_ignored(self, cases, runs):
        # Quality is judged, so small movements are noise.
        a_dataset(cases, count=3)
        before = runner_for(cases, runs, "good", judge=FixtureJudge(), at=NOW).run()
        after = runner_for(
            cases, runs, "good", judge=FixtureJudge(), at=NOW + timedelta(hours=1)
        ).run()
        report = compare(
            after.report.run, after.results, before.report.run, before.results,
            score_threshold=10.0,
        )
        assert report.score_changes == ()

    def test_summary_names_the_counts(self, cases, runs):
        before, after = self.outcomes(cases, runs)
        summary = compare(
            after.report.run, after.results, before.report.run, before.results
        ).summary()
        assert "new failure" in summary and "new pass" in summary


class TestEvalRunStore:
    def test_previous_run_is_the_same_targets_last(self, runs):
        # Comparing model A against model B would report every difference as a
        # regression and train everyone to ignore the report.
        for index, (target, hours) in enumerate(
            [("a", 0), ("b", 1), ("a", 2)]
        ):
            runs.start_run(EvalRun(
                run_id=f"run-{index}", created_at=NOW + timedelta(hours=hours),
                target=target, dataset_size=1,
            ))
        previous = runs.previous_run("run-2")
        assert previous is not None and previous.run_id == "run-0"

    def test_the_first_run_for_a_target_has_no_previous(self, runs):
        runs.start_run(EvalRun(run_id="only", created_at=NOW, target="a", dataset_size=1))
        assert runs.previous_run("only") is None

    def test_previous_run_of_an_unknown_run_is_an_error(self, runs):
        with pytest.raises(EvalRunNotFound):
            runs.previous_run("ghost")

    def test_latest_run_can_be_scoped_to_a_target(self, runs):
        runs.start_run(EvalRun(run_id="a1", created_at=NOW, target="a", dataset_size=1))
        runs.start_run(EvalRun(
            run_id="b1", created_at=NOW + timedelta(hours=1), target="b", dataset_size=1
        ))
        assert runs.latest_run().run_id == "b1"
        assert runs.latest_run(target="a").run_id == "a1"

    def test_results_against_an_unknown_run_are_refused(self, runs):
        with pytest.raises(EvalRunNotFound):
            runs.save_results([EvalResult(
                run_id="ghost", case_id="a", verdict=Verdict.PASS, response="x", latency_ms=1
            )])

    def test_results_can_be_filtered_by_verdict(self, cases, runs):
        a_dataset(cases)
        outcome = runner_for(cases, runs, "poor").run()
        failed = runs.results(outcome.report.run.run_id, verdict=Verdict.FAIL)
        assert failed and all(r.verdict is Verdict.FAIL for r in failed)


class TestGrowth:
    def test_it_counts_the_dataset(self, cases):
        stored = a_dataset(cases, count=5)
        report = growth(cases.cases(), {}, now=NOW)
        assert report.total == len(stored)

    def test_freshness_uses_the_traffic_time_not_the_label_time(self, cases):
        # Re-labelling an old interaction does not make it fresh.
        stored = a_dataset(cases, count=4)
        old = NOW - timedelta(days=200)
        times = {case.case_id: old for case in stored}
        times[stored[0].case_id] = NOW - timedelta(days=2)
        report = growth(cases.cases(), times, now=NOW, window_days=30)
        assert report.fresh == 1
        assert report.freshness == pytest.approx(1 / len(stored))

    def test_unmeasurable_freshness_is_none_not_zero(self, cases):
        # 0% would read as "the dataset is entirely stale", which is a different
        # and much stronger claim than "we cannot tell".
        a_dataset(cases, count=3)
        assert growth(cases.cases(), {}, now=NOW).freshness is None

    def test_it_separates_accepted_from_in_review(self, cases):
        a_dataset(cases, count=3)
        cases.add(make_case(700, status=CaseStatus.REVIEW), embedding=None, embedder="")
        report = growth(cases.cases(), {}, now=NOW)
        assert report.in_review == 1
        assert report.accepted == report.total - 1

    def test_growth_points_accumulate(self, cases):
        a_dataset(cases, count=3)
        report = growth(cases.cases(), {}, now=NOW)
        cumulative = [point.cumulative for point in report.points]
        assert cumulative == sorted(cumulative)
        assert cumulative[-1] == report.total

    def test_it_breaks_down_by_difficulty_and_cluster(self, cases):
        a_dataset(cases, count=4)
        report = growth(cases.cases(), {}, now=NOW)
        assert sum(count for _, count in report.by_difficulty) == report.total
        assert sum(count for _, count in report.by_cluster) == report.total

    def test_an_empty_dataset_reports_zeroes(self, cases):
        report = growth([], {}, now=NOW)
        assert report.total == 0 and report.freshness is None

    def test_the_source_window_is_reported(self, cases):
        stored = a_dataset(cases, count=3)
        times = {
            case.case_id: NOW - timedelta(days=index * 10)
            for index, case in enumerate(stored)
        }
        report = growth(cases.cases(), times, now=NOW)
        assert report.oldest_source < report.newest_source


@pytest.mark.skipif(not DSN, reason="EVALMINE_TEST_POSTGRES_DSN is not set")
class TestPostgresEvalRunStore:
    """The same contract, against the real database."""

    @pytest.fixture
    def postgres(self):
        import psycopg

        from evalmine.store.evalcases_postgres import PostgresEvalCaseRepository
        from evalmine.store.evalruns_postgres import PostgresEvalRunRepository
        from evalmine.store.postgres import PostgresLogRepository, apply_migrations

        from .conftest import make_case as _make_case
        from tests.phase3.conftest import make_log

        apply_migrations(DSN)
        with psycopg.connect(DSN, autocommit=True) as connection:
            connection.execute("TRUNCATE eval_results, eval_runs")
            connection.execute("TRUNCATE eval_cases, review_queue CASCADE")
            connection.execute("TRUNCATE interaction_logs CASCADE")
        PostgresLogRepository(DSN).add_many(
            [make_log(index) for index in range(1000)], first_seen_at=NOW
        )
        return PostgresEvalCaseRepository(DSN), PostgresEvalRunRepository(DSN)

    def test_a_full_run_round_trips(self, postgres):
        cases_store, runs_store = postgres
        a_dataset(cases_store)
        outcome = EvalRunner(
            cases_store, runs_store, target=FixtureTarget("refusing"),
            judge=FixtureJudge(), clock=FixedClock(NOW),
        ).run()
        stored = runs_store.results(outcome.report.run.run_id)
        assert len(stored) == outcome.report.total
        assert {r.case_id for r in stored} == {r.case_id for r in outcome.results}

    def test_dimensions_and_failure_detail_survive(self, postgres):
        cases_store, runs_store = postgres
        a_dataset(cases_store, count=3)
        outcome = EvalRunner(
            cases_store, runs_store, target=FixtureTarget("poor"), clock=FixedClock(NOW)
        ).run()
        stored = runs_store.results(outcome.report.run.run_id, verdict=Verdict.FAIL)
        assert stored
        assert any(r.failure_detail for r in stored)
        assert all(r.dimensions for r in stored)

    def test_previous_run_is_the_same_targets(self, postgres):
        _, runs_store = postgres
        for index, (target, hours) in enumerate([("a", 0), ("b", 1), ("a", 2)]):
            runs_store.start_run(EvalRun(
                run_id=f"pg-{index}", created_at=NOW + timedelta(hours=hours),
                target=target, dataset_size=1,
            ))
        previous = runs_store.previous_run("pg-2")
        assert previous is not None and previous.run_id == "pg-0"

    def test_the_same_target_twice_regresses_nothing_through_the_database(self, postgres):
        cases_store, runs_store = postgres
        a_dataset(cases_store)
        first = EvalRunner(
            cases_store, runs_store, target=FixtureTarget(), clock=FixedClock(NOW)
        ).run()
        second = EvalRunner(
            cases_store, runs_store, target=FixtureTarget(),
            clock=FixedClock(NOW + timedelta(hours=1)),
        ).run()
        report = compare(
            second.report.run, runs_store.results(second.report.run.run_id),
            first.report.run, runs_store.results(first.report.run.run_id),
        )
        assert report.new_failures == () and report.new_passes == ()
