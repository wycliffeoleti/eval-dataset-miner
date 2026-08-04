"""Command line entry point.

Five verbs, matching the five things Phase 1 does: apply the schema, produce
simulated traffic, ingest it, sample from what was stored, and describe the
corpus.

Rendering is kept in pure functions taking data rather than a database, so the
report formats are testable without a service running.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from evalmine.adapters.jsonl import JsonlSource
from evalmine.adapters.otel import OtelSource
from evalmine.core.models import InteractionLog
from evalmine.core.sampling import SamplingMode, SamplingPlan, sample
from evalmine.fixtures.generator import TrafficSpec, generate, write_jsonl, write_otlp
from evalmine.pipeline.ingest import IngestPipeline, IngestReport
from evalmine.redaction.engine import Redactor
from evalmine.redaction.rules import DEFAULT_POLICY, load_policy
from evalmine.store.base import CorpusStats, LogRepository

DSN_ENV = "EVALMINE_POSTGRES_DSN"


class UsageError(Exception):
    """A problem with what the user asked for, not with the data."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalmine",
        description="Mine production LLM logs into a normalized, redacted eval corpus.",
    )
    parser.add_argument(
        "--dsn",
        default=os.environ.get(DSN_ENV),
        help=f"PostgreSQL DSN for the log store (default: ${DSN_ENV})",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("migrate", help="apply the log store schema")

    generate_parser = subparsers.add_parser("generate", help="write simulated production traffic")
    generate_parser.add_argument("--count", type=int, default=5000)
    generate_parser.add_argument("--seed", type=int, default=20260701)
    generate_parser.add_argument("--days", type=int, default=14)
    generate_parser.add_argument("--out", type=Path, default=Path("var/traffic"))
    generate_parser.add_argument(
        "--jsonl-share",
        type=float,
        default=0.6,
        help="fraction written as JSONL; the rest becomes an OTLP trace file",
    )

    ingest_parser = subparsers.add_parser("ingest", help="read sources into the log store")
    ingest_parser.add_argument("--jsonl", type=Path, action="append", default=[])
    ingest_parser.add_argument("--otel", type=Path, action="append", default=[])
    ingest_parser.add_argument(
        "--real",
        action="store_true",
        help="declare these sources as real traffic (default: synthetic)",
    )
    ingest_parser.add_argument("--policy", type=Path, help="TOML redaction policy")
    ingest_parser.add_argument("--batch-size", type=int, default=500)

    sample_parser = subparsers.add_parser("sample", help="draw eval candidates from the store")
    sample_parser.add_argument(
        "--mode", choices=[mode.value for mode in SamplingMode], default="signal_boosted"
    )
    sample_parser.add_argument("--size", type=int, default=200)
    sample_parser.add_argument("--seed", type=int, default=1)
    sample_parser.add_argument("--strata", default="feature,model,status")
    sample_parser.add_argument("--latency-percentile", type=float, default=0.9)
    sample_parser.add_argument("--out", type=Path, help="write the sample as JSONL")

    subparsers.add_parser("stats", help="describe the stored corpus")

    classify_parser = subparsers.add_parser(
        "classify", help="cluster, judge and label a sample of the corpus"
    )
    classify_parser.add_argument("--size", type=int, default=200)
    classify_parser.add_argument("--seed", type=int, default=1)
    classify_parser.add_argument(
        "--mode", choices=[mode.value for mode in SamplingMode], default="signal_boosted"
    )
    classify_parser.add_argument(
        "--embedder",
        choices=("fixture", "ollama"),
        default="ollama",
        help="fixture is deterministic and needs no service; ollama is the real path",
    )
    classify_parser.add_argument("--judge", choices=("fixture", "ollama"), default="ollama")
    classify_parser.add_argument(
        "--adjudicate",
        action="store_true",
        help="let the model settle difficulty for the ambiguous middle band",
    )
    classify_parser.add_argument("--min-cluster-size", type=int, default=15)
    classify_parser.add_argument("--out", type=Path, help="write annotations as JSONL")

    runs_parser = subparsers.add_parser("runs", help="show a stored classification run")
    runs_parser.add_argument("--run-id", help="defaults to the most recent run")

    label_parser = subparsers.add_parser(
        "label", help="turn classified interactions into labelled eval cases"
    )
    label_parser.add_argument("--run-id", help="classification run; defaults to the latest")
    label_parser.add_argument("--limit", type=int, default=100)
    label_parser.add_argument(
        "--runs", type=int, default=3,
        help="labelling passes per case; agreement between them is the confidence",
    )
    label_parser.add_argument("--confidence-threshold", type=float, default=0.75)
    label_parser.add_argument("--duplicate-threshold", type=float, default=0.92)
    label_parser.add_argument("--labeler", choices=("fixture", "ollama"), default="ollama")
    label_parser.add_argument("--golden", choices=("fixture", "ollama"), default="ollama")
    label_parser.add_argument(
        "--deep",
        action="store_true",
        help="generate reference answers with chain-of-thought: ~18x slower, "
             "and the quality benefit is unmeasured (see DECISIONS D24)",
    )
    label_parser.add_argument("--embedder", choices=("fixture", "ollama"), default="ollama")
    label_parser.add_argument("--edge-cases-only", action="store_true")
    label_parser.add_argument("--out", type=Path, help="write the dataset as JSONL")

    cases_parser = subparsers.add_parser("cases", help="the eval dataset")
    cases_parser.add_argument("--status", choices=("accepted", "review", "rejected"))
    cases_parser.add_argument(
        "--difficulty", choices=("simple", "moderate", "hard", "adversarial")
    )
    cases_parser.add_argument("--limit", type=int)
    cases_parser.add_argument("--out", type=Path)

    subparsers.add_parser("review", help="the human review queue")

    coverage_parser = subparsers.add_parser(
        "coverage", help="which traffic clusters the dataset under-covers"
    )
    coverage_parser.add_argument("--run-id", help="classification run; defaults to the latest")

    eval_parser = subparsers.add_parser("eval", help="run the dataset against a model")
    eval_parser.add_argument(
        "--target", default="ollama:nemotron-3-nano:4b",
        help="'ollama:<model>' or 'fixture:<good|poor|refusing|compliant>'",
    )
    eval_parser.add_argument("--limit", type=int)
    eval_parser.add_argument(
        "--judge", choices=("none", "fixture", "ollama"), default="none",
        help="adds a quality dimension; it is reported, never used to fail a case",
    )
    eval_parser.add_argument("--out", type=Path, help="write per-case results as JSONL")
    eval_parser.add_argument(
        "--compare", action="store_true",
        help="also report regressions against this target's previous run",
    )

    regressions_parser = subparsers.add_parser(
        "regressions", help="compare an eval run against a baseline"
    )
    regressions_parser.add_argument("--run-id", help="defaults to the most recent run")
    regressions_parser.add_argument(
        "--baseline", help="defaults to the previous run of the same target"
    )

    growth_parser = subparsers.add_parser("growth", help="how the dataset is doing over time")
    growth_parser.add_argument("--window-days", type=int, default=30)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "generate":
            return _generate(args)
        if args.command == "migrate":
            return _migrate(args)
        if args.command == "ingest":
            return _ingest(args)
        if args.command == "sample":
            return _sample(args)
        if args.command == "classify":
            return _classify(args)
        if args.command == "runs":
            return _runs(args)
        if args.command == "label":
            return _label(args)
        if args.command == "cases":
            return _cases(args)
        if args.command == "review":
            return _review(args)
        if args.command == "coverage":
            return _coverage(args)
        if args.command == "eval":
            return _eval(args)
        if args.command == "regressions":
            return _regressions(args)
        if args.command == "growth":
            return _growth(args)
        return _stats(args)
    except UsageError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def _repository(args) -> LogRepository:
    if not args.dsn:
        raise UsageError(f"this command needs a log store; pass --dsn or set ${DSN_ENV}")
    from evalmine.store.postgres import PostgresLogRepository

    return PostgresLogRepository(args.dsn)


def _generate(args) -> int:
    if not 0.0 <= args.jsonl_share <= 1.0:
        raise UsageError("--jsonl-share must be between 0 and 1")
    records = generate(
        TrafficSpec(count=args.count, seed=args.seed, days=args.days)
    )
    split = int(len(records) * args.jsonl_share)
    jsonl_path = write_jsonl(records[:split], args.out / "traffic.jsonl")
    otlp_path = write_otlp(records[split:], args.out / "traffic-otlp.json")
    print(f"generated {len(records)} synthetic records (seed {args.seed}, {args.days} days)")
    print(f"  {len(records[:split]):>6}  {jsonl_path}")
    print(f"  {len(records[split:]):>6}  {otlp_path}")
    return 0


def _migrate(args) -> int:
    if not args.dsn:
        raise UsageError(f"migrate needs a log store; pass --dsn or set ${DSN_ENV}")
    from evalmine.store.postgres import apply_migrations

    apply_migrations(args.dsn)
    print("schema applied")
    return 0


def _ingest(args) -> int:
    if not args.jsonl and not args.otel:
        raise UsageError("nothing to ingest; pass --jsonl and/or --otel")
    policy = load_policy(args.policy) if args.policy else DEFAULT_POLICY
    synthetic = not args.real
    sources = [JsonlSource(path, synthetic=synthetic) for path in args.jsonl]
    sources += [OtelSource(path, synthetic=synthetic) for path in args.otel]

    pipeline = IngestPipeline(
        _repository(args), redactor=Redactor(policy), batch_size=args.batch_size
    )
    report = pipeline.ingest_all(sources)
    print(render_report(report, policy_id=policy.policy_id))
    # A run that stored nothing but rejected everything is a failure, however
    # calmly it reported itself.
    return 1 if report.read and report.stored == 0 and report.duplicates == 0 else 0


def _sample(args) -> int:
    plan = SamplingPlan(
        mode=SamplingMode(args.mode),
        size=args.size,
        seed=args.seed,
        strata=tuple(key for key in args.strata.split(",") if key),
        latency_percentile=args.latency_percentile,
    )
    population = [stored.log for stored in _repository(args).query()]
    selected = sample(population, plan)
    print(render_sample(selected, population, plan))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            "".join(json.dumps(_as_json(log), ensure_ascii=False) + "\n" for log in selected),
            encoding="utf-8",
        )
        print(f"wrote {len(selected)} records to {args.out}")
    return 0


def _stats(args) -> int:
    print(render_stats(_repository(args).stats()))
    return 0


def _annotations(args):
    from evalmine.store.annotations_postgres import PostgresAnnotationRepository

    if not args.dsn:
        raise UsageError(f"this command needs a log store; pass --dsn or set ${DSN_ENV}")
    return PostgresAnnotationRepository(args.dsn)


def _classify(args) -> int:
    from evalmine.classify.clustering import ClusteringConfig
    from evalmine.classify.difficulty import FixtureAdjudicator, OllamaAdjudicator
    from evalmine.classify.pipeline import ClassifyPipeline, cluster_table
    from evalmine.embedding.fixture import HashingEmbedder
    from evalmine.embedding.ollama import OllamaEmbedder
    from evalmine.judge.fixture import FixtureJudge
    from evalmine.judge.ollama import OllamaJudge

    logs = _repository(args).query()
    if not logs:
        raise UsageError("the corpus is empty; run `evalmine ingest` first")

    plan = SamplingPlan(mode=SamplingMode(args.mode), size=args.size, seed=args.seed)
    selected = sample([stored.log for stored in logs], plan)

    embedder = HashingEmbedder() if args.embedder == "fixture" else OllamaEmbedder()
    judge = FixtureJudge() if args.judge == "fixture" else OllamaJudge()
    adjudicator = None
    if args.adjudicate:
        adjudicator = FixtureAdjudicator() if args.judge == "fixture" else OllamaAdjudicator()

    annotations_store = _annotations(args)
    pipeline = ClassifyPipeline(
        annotations_store,
        embedder=embedder,
        judge=judge,
        adjudicator=adjudicator,
        clustering=ClusteringConfig(min_cluster_size=args.min_cluster_size),
    )
    report = pipeline.classify(selected, seed=args.seed, sampling_mode=args.mode)

    print(render_classify(report))
    print("  clusters")
    print(cluster_table(annotations_store.clusters(report.run_id)))
    print(render_run(annotations_store.summarise(report.run_id)))

    if args.out:
        _write_annotations(args.out, annotations_store.annotations(report.run_id))
        print(f"wrote {report.classified} annotations to {args.out}")

    # A run that classified records but could not judge a single one is a
    # failure, however calmly it reported itself.
    return 1 if report.classified and report.judged == 0 else 0


def _runs(args) -> int:
    store = _annotations(args)
    run = store.get_run(args.run_id) if args.run_id else store.latest_run()
    if run is None:
        raise UsageError("no classification run found; run `evalmine classify` first")
    from evalmine.classify.pipeline import cluster_table

    print(f"run {run.run_id}  {run.created_at:%Y-%m-%d %H:%M}")
    print(f"  embedder      {run.embedder}")
    print(f"  judge         {run.judge} ({run.prompt_version})")
    print(f"  sample        {run.sample_size} via {run.sampling_mode}, seed {run.seed}")
    print("  clusters")
    print(cluster_table(store.clusters(run.run_id)))
    print(render_run(store.summarise(run.run_id)))
    return 0


def _write_annotations(path: Path, annotations) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps(
                {
                    "log_id": annotation.log_id,
                    "run_id": annotation.run_id,
                    "cluster_id": annotation.cluster_id,
                    "cluster_probability": round(annotation.cluster_probability, 4),
                    "difficulty": annotation.difficulty.value,
                    "difficulty_source": annotation.difficulty_source.value,
                    "anomalies": [kind.value for kind in annotation.anomalies],
                    "polarity": annotation.polarity.value,
                    "quality": (
                        {
                            "score": annotation.quality.score,
                            "helpful": annotation.quality.helpful,
                            "accurate": annotation.quality.accurate,
                            "complete": annotation.quality.complete,
                            "rationale": annotation.quality.rationale,
                        }
                        if annotation.quality
                        else None
                    ),
                },
                ensure_ascii=False,
            )
            + "\n"
            for annotation in annotations
        ),
        encoding="utf-8",
    )


def render_classify(report) -> str:
    lines = [
        f"classify  run {report.run_id}",
        f"  classified    {report.classified}",
        f"  clusters      {report.clusters} ({report.noise} novel)",
        f"  edge cases    {report.edge_cases}",
        f"  adversarial   {report.adversarial}",
        f"  judged        {report.judged} "
        f"({report.cache_hits} from cache, {report.inference_calls} inference calls, "
        f"{report.judge_failures} failed)",
    ]
    if report.failures:
        lines.append("  sample of judge failures:")
        for failure in report.failures[:5]:
            lines.append(f"    {failure.log_id[:12]}…: {failure.reason}")
    return "\n".join(lines)


def render_run(summary) -> str:
    lines = [
        f"  annotated     {summary.annotated} "
        f"({summary.judged} judged, {summary.edge_cases} edge cases)",
    ]
    for title, rows in (
        ("by difficulty", summary.by_difficulty),
        ("by polarity", summary.by_polarity),
        ("by anomaly", summary.by_anomaly),
    ):
        if not rows:
            continue
        lines.append(f"  {title}")
        for name, count in rows:
            lines.append(f"    {name:<20} {count:>6}  {_share(count, summary.annotated)}")
    return "\n".join(lines)


def render_report(report: IngestReport, *, policy_id: str) -> str:
    lines = [
        "ingest",
        f"  read        {report.read}",
        f"  stored      {report.stored}",
        f"  duplicates  {report.duplicates}",
        f"  rejected    {report.rejected}",
        f"  redacted    {report.records_redacted} records, "
        f"{report.redaction_hits} hits, policy {policy_id}",
    ]
    if report.rejections:
        lines.append("  sample of rejections:")
        for rejection in report.rejections[:5]:
            lines.append(f"    {rejection.source}: {rejection.reason}")
    return "\n".join(lines)


def render_stats(stats: CorpusStats) -> str:
    if not stats.total:
        return "corpus\n  empty"
    lines = [
        "corpus",
        f"  records       {stats.total}",
        f"  synthetic     {stats.synthetic} ({_share(stats.synthetic, stats.total)})",
        f"  redaction     {stats.redaction_hits} hits",
        f"  window        {stats.earliest:%Y-%m-%d} to {stats.latest:%Y-%m-%d}",
    ]
    for title, rows in (
        ("by feature", stats.by_feature),
        ("by model", stats.by_model),
        ("by status", stats.by_status),
    ):
        lines.append(f"  {title}")
        for name, count in rows:
            lines.append(f"    {name:<24} {count:>7}  {_share(count, stats.total)}")
    return "\n".join(lines)


def render_sample(
    selected: Sequence[InteractionLog], population: Sequence[InteractionLog], plan: SamplingPlan
) -> str:
    def interesting(logs: Sequence[InteractionLog]) -> int:
        return sum(1 for log in logs if log.status.is_failure or log.feedback.is_negative)

    lines = [
        f"sample  mode={plan.mode.value} size={len(selected)} seed={plan.seed}",
        f"  drawn from    {len(population)} records",
        f"  interesting   {interesting(selected)} of {len(selected)} "
        f"({_share(interesting(selected), len(selected))}) "
        f"vs {_share(interesting(population), len(population))} in the corpus",
    ]
    for title, key in (("by feature", "feature"), ("by status", "status")):
        counts: dict[str, int] = {}
        for log in selected:
            value = getattr(log, key)
            name = value.value if hasattr(value, "value") else str(value)
            counts[name] = counts.get(name, 0) + 1
        lines.append(f"  {title}")
        for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            lines.append(f"    {name:<24} {count:>7}  {_share(count, len(selected))}")
    return "\n".join(lines)


def _share(part: int, whole: int) -> str:
    return f"{(100.0 * part / whole):.1f}%" if whole else "0.0%"


def _as_json(log: InteractionLog) -> dict:
    return {
        "log_id": log.log_id,
        "occurred_at": log.occurred_at.isoformat(),
        "feature": log.feature,
        "model": log.model,
        "provider": log.provider,
        "system_prompt": log.system_prompt,
        "user_prompt": log.user_prompt,
        "response_text": log.response_text,
        "status": log.status.value,
        "latency_ms": log.latency_ms,
        "prompt_tokens": log.tokens.prompt,
        "completion_tokens": log.tokens.completion,
        "thumbs": log.feedback.thumbs.value,
        "edited": log.feedback.edited,
        "retry_of": log.feedback.retry_of,
        "regenerations": log.feedback.regenerations,
        "synthetic": log.synthetic,
        "redaction_policy": log.redaction.policy_id if log.redaction else None,
    }



# ---------------------------------------------------------------- phase 3


def _eval_cases(args):
    from evalmine.store.evalcases_postgres import PostgresEvalCaseRepository

    if not args.dsn:
        raise UsageError(f"this command needs a log store; pass --dsn or set ${DSN_ENV}")
    return PostgresEvalCaseRepository(args.dsn)


def _make_embedder(choice: str):
    from evalmine.embedding.fixture import HashingEmbedder
    from evalmine.embedding.ollama import OllamaEmbedder

    return HashingEmbedder() if choice == "fixture" else OllamaEmbedder()


def _label(args) -> int:
    from evalmine.labeling.golden import FixtureGoldenWriter, OllamaGoldenWriter
    from evalmine.labeling.labeler import FixtureLabeler, OllamaLabeler
    from evalmine.labeling.pipeline import LabelPipeline

    annotations_store = _annotations(args)
    run = (
        annotations_store.get_run(args.run_id) if args.run_id else annotations_store.latest_run()
    )
    if run is None:
        raise UsageError("no classification run found; run `evalmine classify` first")

    annotations = annotations_store.annotations(
        run.run_id, edge_cases_only=args.edge_cases_only
    )[: args.limit]
    if not annotations:
        raise UsageError(f"run {run.run_id} has no annotations to label")

    logs = _repository(args)
    by_id = {stored.log.log_id: stored.log for stored in logs.query()}
    pairs = [
        (by_id[annotation.log_id], annotation)
        for annotation in annotations
        if annotation.log_id in by_id
    ]

    labeler = (
        FixtureLabeler(runs=args.runs)
        if args.labeler == "fixture"
        else OllamaLabeler(runs=args.runs)
    )
    writer = (
        FixtureGoldenWriter()
        if args.golden == "fixture"
        else OllamaGoldenWriter(deep=args.deep)
    )
    store = _eval_cases(args)
    pipeline = LabelPipeline(
        store,
        labeler=labeler,
        golden_writer=writer,
        embedder=_make_embedder(args.embedder),
        confidence_threshold=args.confidence_threshold,
        duplicate_threshold=args.duplicate_threshold,
    )
    cluster_labels = {
        cluster.cluster_id: cluster.label for cluster in annotations_store.clusters(run.run_id)
    }
    report = pipeline.label(pairs, cluster_labels=cluster_labels)

    print(render_label(report))
    print(render_dataset(store.stats()))
    if args.out:
        _write_cases(args.out, store.cases())
        print(f"wrote {store.count()} cases to {args.out}")
    # A run that considered records and produced nothing at all is a failure,
    # however calmly it reported itself.
    return 1 if report.considered and report.produced == 0 and not report.already_present else 0


def _cases(args) -> int:
    from evalmine.classify.models import Difficulty
    from evalmine.labeling.models import CaseStatus

    store = _eval_cases(args)
    found = store.cases(
        status=CaseStatus(args.status) if args.status else None,
        difficulty=Difficulty(args.difficulty) if args.difficulty else None,
        limit=args.limit,
    )
    print(render_dataset(store.stats()))
    print(f"  showing {len(found)} case(s)")
    for case in found[:10]:
        expected = case.labels.expected_behaviour.value
        print(
            f"    {case.case_id[:12]}…  {case.difficulty.value:<12} {expected:<14} "
            f"q{case.labels.expected_quality} "
            f"conf {case.labels.confidence.value:.2f}  {case.prompt[:56]}"
        )
    if args.out:
        _write_cases(args.out, found)
        print(f"wrote {len(found)} cases to {args.out}")
    return 0


def _review(args) -> int:
    queue = _eval_cases(args).review_queue()
    if not queue:
        print("review queue\n  empty")
        return 0
    print(f"review queue\n  {len(queue)} case(s) awaiting a human")
    for item in queue[:20]:
        scores = ", ".join(str(score) for score in item.run_scores)
        print(
            f"    {item.case_id[:12]}…  conf {item.confidence.value:.2f} "
            f"({item.confidence.runs} runs: {scores})  {item.reason[:70]}"
        )
    if len(queue) > 20:
        print(f"    ... and {len(queue) - 20} more")
    return 0


def _coverage(args) -> int:
    from evalmine.labeling.coverage import coverage, render_coverage

    annotations_store = _annotations(args)
    run = (
        annotations_store.get_run(args.run_id) if args.run_id else annotations_store.latest_run()
    )
    if run is None:
        raise UsageError("no classification run found; run `evalmine classify` first")
    rows = coverage(
        annotations_store.clusters(run.run_id), _eval_cases(args).cases_per_cluster()
    )
    print(f"coverage for run {run.run_id}")
    print(render_coverage(rows))
    untested = [row for row in rows if row.is_untested]
    if untested:
        print(f"  {len(untested)} cluster(s) have no eval cases at all")
    return 0


def _write_cases(path: Path, cases) -> None:
    from evalmine.labeling.pipeline import as_json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(as_json(case), ensure_ascii=False) + "\n" for case in cases),
        encoding="utf-8",
    )


def render_label(report) -> str:
    lines = [
        "label",
        f"  considered      {report.considered}",
        f"  accepted        {report.accepted}",
        f"  sent to review  {report.queued_for_review} "
        f"({report.inconsistent} inconsistent, {report.low_confidence} low confidence)",
        f"  duplicates      {report.duplicates}",
        f"  already present {report.already_present}",
        f"  no golden       {report.no_golden}",
    ]
    if report.rejection_samples:
        lines.append("  sample of rejections:")
        for sample in report.rejection_samples[:5]:
            lines.append(f"    {sample}")
    return "\n".join(lines)


def render_dataset(stats) -> str:
    if not stats.total:
        return "dataset\n  empty"
    lines = [
        "dataset",
        f"  cases           {stats.total}",
        f"  accepted        {stats.accepted} ({_share(stats.accepted, stats.total)})",
        f"  in review       {stats.in_review} ({_share(stats.in_review, stats.total)})",
        f"  adversarial     {stats.adversarial}",
        f"  rule-decided    {stats.rules_decided} behaviours",
        f"  mean confidence {stats.mean_confidence:.2f}",
    ]
    for title, rows in (
        ("by difficulty", stats.by_difficulty),
        ("by expected behaviour", stats.by_behaviour),
    ):
        lines.append(f"  {title}")
        for name, count in rows:
            lines.append(f"    {name:<20} {count:>6}  {_share(count, stats.total)}")
    return "\n".join(lines)


# ---------------------------------------------------------------- phase 4


def _eval_runs(args):
    from evalmine.store.evalruns_postgres import PostgresEvalRunRepository

    if not args.dsn:
        raise UsageError(f"this command needs a log store; pass --dsn or set ${DSN_ENV}")
    return PostgresEvalRunRepository(args.dsn)


def _make_target(spec: str):
    from evalmine.evaluate.target import FixtureTarget, OllamaTarget

    kind, _, name = spec.partition(":")
    if kind == "fixture":
        try:
            return FixtureTarget(name or "good")
        except ValueError as error:
            raise UsageError(str(error)) from None
    if kind == "ollama":
        if not name:
            raise UsageError("an ollama target needs a model, e.g. ollama:phi4-mini")
        return OllamaTarget(name)
    raise UsageError(f"unknown target {spec!r}; use 'ollama:<model>' or 'fixture:<quality>'")


def _make_judge(choice: str):
    from evalmine.judge.fixture import FixtureJudge
    from evalmine.judge.ollama import OllamaJudge

    if choice == "fixture":
        return FixtureJudge()
    if choice == "ollama":
        return OllamaJudge()
    return None


def _eval(args) -> int:
    from evalmine.evaluate.regression import compare
    from evalmine.evaluate.runner import EvalRunner

    cases_store = _eval_cases(args)
    if not cases_store.count():
        raise UsageError("the eval dataset is empty; run `evalmine label` first")

    runs_store = _eval_runs(args)
    outcome = EvalRunner(
        cases_store, runs_store,
        target=_make_target(args.target), judge=_make_judge(args.judge),
    ).run(limit=args.limit)
    print(render_eval(outcome.report))

    if args.compare:
        baseline = runs_store.previous_run(outcome.report.run.run_id)
        if baseline is None:
            print("\nregressions\n  no earlier run for this target to compare against")
        else:
            print()
            print(render_regressions(compare(
                outcome.report.run, outcome.results,
                baseline, runs_store.results(baseline.run_id),
            )))

    if args.out:
        _write_results(args.out, outcome.results)
        print(f"wrote {len(outcome.results)} results to {args.out}")
    return 0


def _regressions(args) -> int:
    from evalmine.evaluate.regression import compare

    runs_store = _eval_runs(args)
    run = runs_store.get_run(args.run_id) if args.run_id else runs_store.latest_run()
    if run is None:
        raise UsageError("no eval run found; run `evalmine eval` first")
    baseline = (
        runs_store.get_run(args.baseline) if args.baseline
        else runs_store.previous_run(run.run_id)
    )
    if baseline is None:
        raise UsageError(
            f"no baseline for run {run.run_id}; it is the first run for target {run.target}"
        )
    print(render_regressions(compare(
        run, runs_store.results(run.run_id),
        baseline, runs_store.results(baseline.run_id),
    )))
    return 0


def _growth(args) -> int:
    from datetime import datetime, timezone

    from evalmine.evaluate.growth import growth

    cases_store = _eval_cases(args)
    cases = cases_store.cases()
    if not cases:
        raise UsageError("the eval dataset is empty; run `evalmine label` first")
    print(render_growth(growth(
        cases, _source_times(args), now=datetime.now(timezone.utc),
        window_days=args.window_days,
    )))
    return 0


def _source_times(args) -> dict:
    """When the traffic behind each case happened, for freshness."""
    import psycopg

    with psycopg.connect(args.dsn, autocommit=True) as connection, connection.cursor() as cursor:
        cursor.execute(
            "SELECT c.case_id, l.occurred_at "
            "FROM eval_cases c JOIN interaction_logs l ON l.log_id = c.log_id"
        )
        return {case_id: moment for case_id, moment in cursor.fetchall() if moment}


def _write_results(path: Path, results) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(
            json.dumps({
                "case_id": result.case_id,
                "verdict": result.verdict.value,
                "difficulty": result.difficulty.value,
                "cluster_id": result.cluster_id,
                "latency_ms": result.latency_ms,
                "failure_detail": result.failure_detail,
                "dimensions": [
                    {"dimension": d.dimension.value, "passed": d.passed, "score": d.score,
                     "detail": d.detail}
                    for d in result.dimensions
                ],
                "response": result.response,
            }, ensure_ascii=False) + "\n"
            for result in results
        ),
        encoding="utf-8",
    )


def _rate(value) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def render_eval(report) -> str:
    lines = [
        f"eval  run {report.run.run_id}",
        f"  target        {report.run.target}",
        f"  cases         {report.total}",
        f"  passed        {report.passed}",
        f"  failed        {report.failed}",
        # Shown next to the rate on purpose: the rate deliberately excludes
        # these, and a reader has to be able to see how many were excluded.
        f"  indeterminate {report.indeterminate} (excluded from the pass rate)",
        f"  pass rate     {_rate(report.pass_rate)} of {report.determinable} determinable",
    ]
    if report.target_failures:
        lines.append(f"  target errors {report.target_failures}")
    if report.mean_quality is not None:
        lines.append(f"  mean quality  {report.mean_quality:.2f} (reported, never gating)")
    for title, rows in (
        ("by difficulty", report.by_difficulty),
        ("by dimension", report.by_dimension),
        ("by cluster", report.by_cluster),
    ):
        if not rows:
            continue
        lines.append(f"  {title}")
        for row in rows[:10]:
            lines.append(
                f"    {row.name:<16} {row.passed:>4}/{row.determinable:<4} "
                f"{_rate(row.pass_rate):>7}"
                + (f"  ({row.indeterminate} indeterminate)" if row.indeterminate else "")
            )
    return "\n".join(lines)


def render_regressions(report) -> str:
    lines = [
        f"regressions  {report.run.run_id} vs {report.baseline.run_id}",
        f"  targets       {report.baseline.target} -> {report.run.target}",
        f"  compared      {report.compared} shared case(s)",
        f"  new failures  {len(report.new_failures)}",
        f"  new passes    {len(report.new_passes)}",
        f"  unchanged     {report.unchanged}",
    ]
    if report.only_in_run or report.only_in_baseline:
        # The dataset grows between runs; a new case that fails has not
        # regressed, so these are reported rather than counted as changes.
        lines.append(
            f"  not shared    {len(report.only_in_run)} new, "
            f"{len(report.only_in_baseline)} gone"
        )
    for change in report.new_failures[:10]:
        lines.append(f"    REGRESSED  {change.case_id[:12]}…  {change.detail[:70]}")
    for change in report.new_passes[:5]:
        lines.append(f"    FIXED      {change.case_id[:12]}…")
    if report.score_changes:
        lines.append("  quality changes")
        for change in report.score_changes[:5]:
            lines.append(
                f"    {change.case_id[:12]}…  {change.before:.1f} -> {change.after:.1f} "
                f"({change.delta:+.1f})"
            )
    if report.category_shifts:
        lines.append("  category shifts")
        for shift in report.category_shifts[:8]:
            lines.append(
                f"    {shift.name:<24} {shift.before:.0%} -> {shift.after:.0%} "
                f"({shift.delta:+.0%})"
            )
    lines.append(
        "  VERDICT       " + ("regressions found" if report.has_regressions else "no regressions")
    )
    return "\n".join(lines)


def render_growth(report) -> str:
    lines = [
        "dataset growth",
        f"  cases           {report.total}",
        f"  accepted        {report.accepted}",
        f"  in review       {report.in_review} ({_rate(report.human_reviewed_share)})",
        f"  freshness       {_rate(report.freshness)} from the last "
        f"{report.window_days} days of traffic",
    ]
    if report.with_source_time < report.total:
        lines.append(
            f"  measurable      {report.with_source_time} of {report.total} "
            "cases have a source timestamp"
        )
    if report.oldest_source and report.newest_source:
        lines.append(
            f"  traffic window  {report.oldest_source:%Y-%m-%d} to "
            f"{report.newest_source:%Y-%m-%d}"
        )
    lines.append("  by difficulty")
    for name, count in report.by_difficulty:
        lines.append(f"    {name:<16} {count:>5}  {_share(count, report.total)}")
    if report.points:
        lines.append("  growth")
        for point in report.points[-8:]:
            lines.append(f"    {point.day}  +{point.added:<4} -> {point.cumulative}")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
