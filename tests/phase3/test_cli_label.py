"""The label, cases, review and coverage commands.

Rendering is tested as pure functions, so report formats are covered with no
database. The full command path runs in scripts/acceptance_phase3.sh.
"""

import pytest

from evalmine.cli import build_parser, main, render_dataset, render_label
from evalmine.labeling.pipeline import LabelReport
from evalmine.store.evalcases import DatasetStats


class TestParser:
    def test_label_defaults_to_the_real_models(self):
        args = build_parser().parse_args(["label"])
        assert args.labeler == "ollama" and args.golden == "ollama"
        assert args.embedder == "ollama"

    def test_three_runs_by_default(self):
        # One run agrees with itself, so a default of 1 would silently disable
        # the confidence gate.
        assert build_parser().parse_args(["label"]).runs == 3

    def test_the_guides_duplicate_threshold_is_the_default(self):
        assert build_parser().parse_args(["label"]).duplicate_threshold == 0.92

    def test_fixtures_can_be_selected(self):
        args = build_parser().parse_args(
            ["label", "--labeler", "fixture", "--golden", "fixture", "--embedder", "fixture"]
        )
        assert (args.labeler, args.golden, args.embedder) == ("fixture",) * 3

    def test_edge_cases_only_is_opt_in(self):
        assert build_parser().parse_args(["label"]).edge_cases_only is False
        assert build_parser().parse_args(["label", "--edge-cases-only"]).edge_cases_only is True

    def test_cases_can_be_filtered(self):
        args = build_parser().parse_args(
            ["cases", "--status", "review", "--difficulty", "adversarial"]
        )
        assert args.status == "review" and args.difficulty == "adversarial"

    def test_an_unknown_status_is_refused(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["cases", "--status", "maybe"])


class TestUsageErrors:
    @pytest.mark.parametrize("argv", [["label"], ["cases"], ["review"], ["coverage"]])
    def test_a_missing_dsn_is_a_usage_error_not_a_traceback(self, argv, capsys, monkeypatch):
        monkeypatch.delenv("EVALMINE_POSTGRES_DSN", raising=False)
        assert main(argv) == 2
        assert "--dsn" in capsys.readouterr().err


class TestRenderLabel:
    def test_every_outcome_is_shown(self):
        text = render_label(
            LabelReport(
                considered=100, accepted=60, queued_for_review=20, duplicates=15,
                already_present=3, no_golden=2, inconsistent=8, low_confidence=12,
            )
        )
        for expected in ("considered", "100", "accepted", "60", "review", "20",
                         "duplicates", "15", "inconsistent", "low confidence"):
            assert expected in text

    def test_rejections_are_sampled_for_triage(self):
        text = render_label(
            LabelReport(considered=1, duplicates=1,
                        rejection_samples=("abc…: near-duplicate of def… at 0.981",))
        )
        assert "near-duplicate" in text


class TestRenderDataset:
    def test_an_empty_dataset_says_so(self):
        assert "empty" in render_dataset(DatasetStats(0, 0, 0, 0, 0, 0.0, (), (), ()))

    def test_it_shows_what_was_not_trusted_to_a_model(self):
        stats = DatasetStats(
            total=100, accepted=80, in_review=20, adversarial=5, rules_decided=5,
            mean_confidence=0.87,
            by_difficulty=(("simple", 70), ("hard", 30)),
            by_behaviour=(("should_answer", 95), ("should_refuse", 5)),
            per_cluster=((0, 60), (1, 40)),
        )
        text = render_dataset(stats)
        assert "rule-decided    5" in text
        assert "mean confidence 0.87" in text
        assert "should_refuse" in text
        assert "80.0%" in text
