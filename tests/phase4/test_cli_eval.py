"""The eval, regressions and growth commands."""

from datetime import datetime, timedelta, timezone

import pytest

from evalmine.classify.models import Difficulty
from evalmine.cli import (
    build_parser,
    main,
    render_eval,
    render_growth,
    render_regressions,
)
from evalmine.evaluate.growth import GrowthPoint, GrowthReport
from evalmine.evaluate.models import Breakdown, EvalReport, EvalRun, Verdict
from evalmine.evaluate.regression import CaseChange, CategoryShift, RegressionReport, ScoreChange
from evalmine.evaluate.target import FixtureTarget, OllamaTarget

UTC = timezone.utc
NOW = datetime(2026, 8, 4, tzinfo=UTC)


def a_run(run_id="eval-1", target="fixture/good") -> EvalRun:
    return EvalRun(run_id=run_id, created_at=NOW, target=target, dataset_size=10)


class TestParser:
    def test_the_target_defaults_to_a_real_model(self):
        assert build_parser().parse_args(["eval"]).target.startswith("ollama:")

    def test_the_judge_is_off_by_default(self):
        # It costs inference and cannot change a verdict, so it is opt-in.
        assert build_parser().parse_args(["eval"]).judge == "none"

    def test_comparison_is_opt_in(self):
        assert build_parser().parse_args(["eval"]).compare is False
        assert build_parser().parse_args(["eval", "--compare"]).compare is True

    def test_the_freshness_window_matches_the_guide(self):
        assert build_parser().parse_args(["growth"]).window_days == 30

    def test_a_baseline_can_be_named(self):
        args = build_parser().parse_args(["regressions", "--baseline", "eval-7"])
        assert args.baseline == "eval-7"


class TestTargetSpecs:
    def test_a_fixture_target_is_built(self):
        from evalmine.cli import _make_target

        assert isinstance(_make_target("fixture:poor"), FixtureTarget)

    def test_an_ollama_target_is_built(self):
        from evalmine.cli import _make_target

        assert isinstance(_make_target("ollama:phi4-mini"), OllamaTarget)

    def test_an_ollama_target_without_a_model_is_a_usage_error(self):
        from evalmine.cli import UsageError, _make_target

        with pytest.raises(UsageError):
            _make_target("ollama:")

    def test_an_unknown_target_kind_is_a_usage_error(self):
        from evalmine.cli import UsageError, _make_target

        with pytest.raises(UsageError):
            _make_target("openai:gpt-4o")

    def test_an_unknown_fixture_quality_is_a_usage_error(self):
        from evalmine.cli import UsageError, _make_target

        with pytest.raises(UsageError):
            _make_target("fixture:excellent")


class TestUsageErrors:
    @pytest.mark.parametrize("argv", [["eval"], ["regressions"], ["growth"]])
    def test_a_missing_dsn_is_a_usage_error(self, argv, capsys, monkeypatch):
        monkeypatch.delenv("EVALMINE_POSTGRES_DSN", raising=False)
        assert main(argv) == 2
        assert "--dsn" in capsys.readouterr().err


class TestRenderEval:
    def test_the_pass_rate_is_shown_against_determinable_cases(self):
        text = render_eval(EvalReport(run=a_run(), passed=6, failed=2, indeterminate=2))
        assert "75.0% of 8 determinable" in text
        # The exclusion must be visible, or the rate is misleading.
        assert "indeterminate 2 (excluded from the pass rate)" in text

    def test_a_run_with_nothing_determinable_shows_no_rate(self):
        # Not 100%. A rate over nothing is not a perfect score.
        text = render_eval(EvalReport(run=a_run(), passed=0, failed=0, indeterminate=3))
        assert "n/a" in text

    def test_quality_is_labelled_as_non_gating(self):
        text = render_eval(
            EvalReport(run=a_run(), passed=1, failed=0, indeterminate=0, mean_quality=4.2)
        )
        assert "never gating" in text

    def test_breakdowns_are_shown(self):
        text = render_eval(EvalReport(
            run=a_run(), passed=3, failed=1, indeterminate=0,
            by_difficulty=(Breakdown("simple", 3, 1, 0),),
            by_dimension=(Breakdown("assertions", 3, 1, 0),),
        ))
        assert "simple" in text and "assertions" in text

    def test_target_errors_are_surfaced(self):
        text = render_eval(
            EvalReport(run=a_run(), passed=0, failed=3, indeterminate=0, target_failures=3)
        )
        assert "target errors 3" in text


class TestRenderRegressions:
    def test_a_clean_comparison_says_so(self):
        text = render_regressions(RegressionReport(
            run=a_run("eval-2"), baseline=a_run("eval-1"), unchanged=10
        ))
        assert "no regressions" in text
        assert "new failures  0" in text

    def test_regressions_are_named_with_their_reason(self):
        text = render_regressions(RegressionReport(
            run=a_run("eval-2"), baseline=a_run("eval-1"),
            new_failures=(CaseChange("a" * 64, Verdict.PASS, Verdict.FAIL,
                                     "missing required text 'Settings'"),),
        ))
        assert "REGRESSED" in text
        assert "missing required text" in text
        assert "regressions found" in text

    def test_fixes_are_reported_too(self):
        text = render_regressions(RegressionReport(
            run=a_run("eval-2"), baseline=a_run("eval-1"),
            new_passes=(CaseChange("b" * 64, Verdict.FAIL, Verdict.PASS),),
        ))
        assert "FIXED" in text

    def test_both_targets_are_named(self):
        # Otherwise a model comparison reads as a degradation over time.
        text = render_regressions(RegressionReport(
            run=a_run("eval-2", "ollama/phi4-mini"),
            baseline=a_run("eval-1", "ollama/nemotron-3-nano:4b"),
        ))
        assert "nemotron-3-nano:4b -> ollama/phi4-mini" in text

    def test_unshared_cases_are_reported_separately(self):
        text = render_regressions(RegressionReport(
            run=a_run("eval-2"), baseline=a_run("eval-1"), only_in_run=("c" * 64,)
        ))
        assert "not shared" in text

    def test_score_and_category_movement_is_shown(self):
        text = render_regressions(RegressionReport(
            run=a_run("eval-2"), baseline=a_run("eval-1"),
            score_changes=(ScoreChange("d" * 64, 4.0, 2.0),),
            category_shifts=(CategoryShift("difficulty hard", 0.9, 0.5),),
        ))
        assert "-2.0" in text
        assert "difficulty hard" in text and "-40%" in text


class TestRenderGrowth:
    def report(self, **overrides) -> GrowthReport:
        fields = dict(
            total=100, accepted=80, in_review=20, with_source_time=100, fresh=65,
            window_days=30,
            by_difficulty=(("simple", 70), ("hard", 30)),
            points=(GrowthPoint("2026-08-01", 40, 40), GrowthPoint("2026-08-04", 60, 100)),
            oldest_source=NOW - timedelta(days=90), newest_source=NOW,
        )
        fields.update(overrides)
        return GrowthReport(**fields)

    def test_freshness_is_the_headline(self):
        text = render_growth(self.report())
        assert "65.0% from the last 30 days" in text

    def test_unmeasurable_freshness_shows_as_not_available(self):
        # Not 0%, which would read as "entirely stale".
        text = render_growth(self.report(with_source_time=0, fresh=0))
        assert "n/a" in text

    def test_partial_measurability_is_disclosed(self):
        text = render_growth(self.report(with_source_time=60))
        assert "60 of 100 cases have a source timestamp" in text

    def test_the_growth_curve_is_shown(self):
        text = render_growth(self.report())
        assert "2026-08-04" in text and "-> 100" in text

    def test_human_review_share_is_shown(self):
        assert "20.0%" in render_growth(self.report())
