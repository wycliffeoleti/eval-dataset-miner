"""The command line.

Rendering is tested as pure functions over data, so the report formats are
covered with no database running. The commands that touch the store are exercised
end to end by ``scripts/acceptance_phase1.sh``.
"""

import json
from datetime import datetime, timedelta, timezone

import pytest

from evalmine.cli import build_parser, main, render_report, render_sample, render_stats
from evalmine.core.models import (
    CallStatus,
    FeedbackSignal,
    InteractionLog,
    RedactionReport,
    Thumbs,
    TokenUsage,
)
from evalmine.core.sampling import SamplingMode, SamplingPlan
from evalmine.core.validation import Rejected
from evalmine.pipeline.ingest import IngestReport
from evalmine.store.base import CorpusStats

UTC = timezone.utc
CLEAN = RedactionReport(policy_id="default/1")


def make_log(index: int, **overrides) -> InteractionLog:
    fields = dict(
        log_id=str(index).zfill(64),
        occurred_at=datetime(2026, 7, 1, tzinfo=UTC) + timedelta(minutes=index),
        feature="support_chat",
        model="qwen3.5:9b",
        provider="ollama",
        user_prompt=f"question {index}",
        response_text=f"answer {index}",
        status=CallStatus.OK,
        latency_ms=500,
        tokens=TokenUsage(prompt=10, completion=10),
        synthetic=True,
        redaction=CLEAN,
    )
    fields.update(overrides)
    return InteractionLog(**fields)


class TestGenerateCommand:
    def test_writes_both_encodings(self, tmp_path, capsys):
        code = main(["generate", "--count", "50", "--seed", "5", "--out", str(tmp_path)])
        assert code == 0
        jsonl = tmp_path / "traffic.jsonl"
        otlp = tmp_path / "traffic-otlp.json"
        assert jsonl.exists() and otlp.exists()
        assert len(jsonl.read_text().splitlines()) == 30  # 60% share
        assert len(json.loads(otlp.read_text())["resourceSpans"][0]["scopeSpans"][0]["spans"]) == 20
        assert "50 synthetic records" in capsys.readouterr().out

    def test_share_of_one_writes_everything_as_jsonl(self, tmp_path):
        main(["generate", "--count", "20", "--out", str(tmp_path), "--jsonl-share", "1.0"])
        assert len((tmp_path / "traffic.jsonl").read_text().splitlines()) == 20

    def test_an_out_of_range_share_is_a_usage_error(self, tmp_path, capsys):
        code = main(["generate", "--count", "5", "--out", str(tmp_path), "--jsonl-share", "2"])
        assert code == 2
        assert "jsonl-share" in capsys.readouterr().err

    def test_generation_needs_no_log_store(self, tmp_path):
        # Producing fixtures must not require a database; otherwise there is no
        # way to prepare an acceptance run before the stack is up.
        assert main(["generate", "--count", "5", "--out", str(tmp_path)]) == 0

    def test_the_same_seed_gives_the_same_file(self, tmp_path):
        main(["generate", "--count", "40", "--seed", "3", "--out", str(tmp_path / "a")])
        main(["generate", "--count", "40", "--seed", "3", "--out", str(tmp_path / "b")])
        assert (tmp_path / "a" / "traffic.jsonl").read_text() == (
            tmp_path / "b" / "traffic.jsonl"
        ).read_text()


class TestStoreCommandsWithoutADsn:
    @pytest.mark.parametrize(
        "argv",
        [
            ["stats"],
            ["migrate"],
            ["sample"],
            ["ingest", "--jsonl", "a.jsonl"],
        ],
    )
    def test_a_missing_dsn_is_a_usage_error_not_a_traceback(self, argv, capsys, monkeypatch):
        monkeypatch.delenv("EVALMINE_POSTGRES_DSN", raising=False)
        assert main(argv) == 2
        assert "--dsn" in capsys.readouterr().err

    def test_ingest_with_no_sources_is_a_usage_error(self, capsys):
        assert main(["--dsn", "postgresql://unused", "ingest"]) == 2
        assert "nothing to ingest" in capsys.readouterr().err


class TestParser:
    def test_sources_accumulate(self):
        args = build_parser().parse_args(
            ["ingest", "--jsonl", "a.jsonl", "--jsonl", "b.jsonl", "--otel", "t.json"]
        )
        assert len(args.jsonl) == 2 and len(args.otel) == 1

    def test_traffic_is_declared_synthetic_unless_told_otherwise(self):
        assert build_parser().parse_args(["ingest"]).real is False
        assert build_parser().parse_args(["ingest", "--real"]).real is True

    def test_the_dsn_comes_from_the_environment_by_default(self, monkeypatch):
        monkeypatch.setenv("EVALMINE_POSTGRES_DSN", "postgresql://from-env")
        assert build_parser().parse_args(["stats"]).dsn == "postgresql://from-env"

    def test_an_unknown_command_exits_rather_than_guessing(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["frobnicate"])


class TestRenderReport:
    def test_every_count_is_shown(self):
        text = render_report(
            IngestReport(read=10, rejected=2, stored=7, duplicates=1, redaction_hits=5,
                         records_redacted=3),
            policy_id="default/1",
        )
        for expected in ("read", "10", "stored", "7", "duplicates", "rejected", "default/1"):
            assert expected in text

    def test_rejections_are_summarised_for_triage(self):
        text = render_report(
            IngestReport(
                read=1,
                rejected=1,
                rejections=(Rejected(reason="model is required", source="jsonl:a#3", field="model"),),
            ),
            policy_id="default/1",
        )
        assert "jsonl:a#3" in text and "model is required" in text


class TestRenderStats:
    def test_an_empty_corpus_says_so(self):
        assert "empty" in render_stats(CorpusStats(0, 0, 0, None, None, (), (), ()))

    def test_segments_and_shares_are_shown(self):
        stats = CorpusStats(
            total=100,
            synthetic=100,
            redaction_hits=12,
            earliest=datetime(2026, 7, 1, tzinfo=UTC),
            latest=datetime(2026, 7, 15, tzinfo=UTC),
            by_feature=(("support_chat", 60), ("billing_assistant", 40)),
            by_model=(("qwen3.5:9b", 100),),
            by_status=(("ok", 90), ("error", 10)),
        )
        text = render_stats(stats)
        assert "support_chat" in text and "60.0%" in text
        assert "2026-07-01 to 2026-07-15" in text
        assert "12 hits" in text


class TestRenderSample:
    def test_it_contrasts_the_sample_with_the_corpus(self):
        population = [make_log(index) for index in range(90)]
        population += [
            make_log(100 + index, status=CallStatus.ERROR, response_text="")
            for index in range(10)
        ]
        selected = population[90:]
        text = render_sample(
            selected,
            population,
            SamplingPlan(mode=SamplingMode.SIGNAL_BOOSTED, size=10, seed=1),
        )
        # The whole claim of signal boosting is that the sample is denser in
        # trouble than the corpus. The report has to show both numbers or the
        # claim is unverifiable.
        assert "100.0%" in text and "10.0%" in text
        assert "signal_boosted" in text

    def test_negative_feedback_counts_as_interesting(self):
        population = [make_log(index) for index in range(10)]
        selected = [make_log(0, feedback=FeedbackSignal(thumbs=Thumbs.DOWN))]
        assert "1 of 1" in render_sample(
            selected, population, SamplingPlan(mode=SamplingMode.UNIFORM, size=1, seed=1)
        )

    def test_an_empty_sample_does_not_divide_by_zero(self):
        text = render_sample([], [], SamplingPlan(mode=SamplingMode.UNIFORM, size=0, seed=1))
        assert "0.0%" in text
