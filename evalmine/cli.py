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


if __name__ == "__main__":
    raise SystemExit(main())
