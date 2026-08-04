"""The classify and runs commands.

Rendering is tested as pure functions over data, so report formats are covered
with no database. The full command path is exercised by
``scripts/acceptance_phase2.sh``.
"""

import pytest

from evalmine.classify.models import (
    Annotation,
    AnomalyKind,
    ClassificationRun,
    Difficulty,
    DifficultySource,
    QualityVerdict,
)
from evalmine.classify.pipeline import ClassifyReport
from evalmine.cli import build_parser, main, render_classify, render_run
from evalmine.judge.base import JudgeFailure
from evalmine.store.annotations import summarise

from datetime import datetime, timezone

UTC = timezone.utc


def a_run() -> ClassificationRun:
    return ClassificationRun(
        run_id="run-1", created_at=datetime(2026, 8, 4, tzinfo=UTC), embedder="hashing/256",
        judge="fixture", prompt_version="fixture/1", min_cluster_size=15,
        sample_size=4, seed=1,
    )


def an_annotation(index: int, **overrides) -> Annotation:
    fields = dict(
        run_id="run-1", log_id=f"{index:064d}", cluster_id=1, cluster_probability=0.9,
        difficulty=Difficulty.SIMPLE, difficulty_source=DifficultySource.FEATURES,
    )
    fields.update(overrides)
    return Annotation(**fields)


class TestParser:
    def test_classify_defaults_to_the_real_models(self):
        # The offline fixtures exist for tests; a human running the command
        # wants the real thing unless they say otherwise.
        args = build_parser().parse_args(["classify"])
        assert args.embedder == "ollama" and args.judge == "ollama"

    def test_fixtures_can_be_selected(self):
        args = build_parser().parse_args(["classify", "--embedder", "fixture", "--judge", "fixture"])
        assert args.embedder == "fixture" and args.judge == "fixture"

    def test_adjudication_is_opt_in(self):
        # It costs an inference call per ambiguous record, so it is not free and
        # should not be silently on.
        assert build_parser().parse_args(["classify"]).adjudicate is False
        assert build_parser().parse_args(["classify", "--adjudicate"]).adjudicate is True

    def test_runs_defaults_to_the_latest(self):
        assert build_parser().parse_args(["runs"]).run_id is None

    def test_an_unknown_embedder_is_refused(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["classify", "--embedder", "gpt4"])


class TestUsageErrors:
    @pytest.mark.parametrize("argv", [["classify"], ["runs"]])
    def test_a_missing_dsn_is_a_usage_error_not_a_traceback(self, argv, capsys, monkeypatch):
        monkeypatch.delenv("EVALMINE_POSTGRES_DSN", raising=False)
        assert main(argv) == 2
        assert "--dsn" in capsys.readouterr().err


class TestRenderClassify:
    def test_every_count_appears(self):
        text = render_classify(
            ClassifyReport(
                run_id="run-1", classified=200, clusters=8, noise=12, edge_cases=40,
                judged=195, cache_hits=100, judge_failures=5, adversarial=3,
            )
        )
        for expected in ("run-1", "200", "8", "12 novel", "40", "195", "100 from cache", "3"):
            assert expected in text

    def test_inference_calls_are_shown_separately_from_judgements(self):
        # The number that matters when deciding whether a re-run is affordable.
        text = render_classify(
            ClassifyReport(run_id="r", classified=10, judged=10, cache_hits=10)
        )
        assert "0 inference calls" in text

    def test_judge_failures_are_summarised_for_triage(self):
        text = render_classify(
            ClassifyReport(
                run_id="r", classified=1, judge_failures=1,
                failures=(JudgeFailure(log_id="a" * 64, reason="model said no"),),
            )
        )
        assert "model said no" in text


class TestRenderRun:
    def test_it_shows_the_distributions(self):
        annotations = [
            an_annotation(1, quality=_verdict(5)),
            an_annotation(2, difficulty=Difficulty.HARD, anomalies=(AnomalyKind.NOVEL,)),
            an_annotation(3, difficulty=Difficulty.ADVERSARIAL),
            an_annotation(4, quality=_verdict(1)),
        ]
        text = render_run(summarise(a_run(), annotations))
        assert "annotated     4" in text
        assert "simple" in text and "adversarial" in text
        assert "positive" in text and "negative" in text
        assert "novel" in text

    def test_an_empty_run_renders_without_dividing_by_zero(self):
        text = render_run(summarise(a_run(), []))
        assert "annotated     0" in text


def _verdict(score: int) -> QualityVerdict:
    return QualityVerdict(
        score=score, helpful=score, accurate=score, complete=score,
        rationale="r", judge_id="fixture", prompt_version="fixture/1",
    )
