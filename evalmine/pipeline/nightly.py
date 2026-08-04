"""The whole pipeline, once, then exit.

The guide asks for a nightly cron job that samples new logs, classifies,
auto-labels, deduplicates and adds to the dataset. This is that job. It is a
one-shot process rather than a daemon with a sleep loop, for two reasons: cron
and systemd already solve scheduling better than a re-implementation would, and
a process that runs and exits can be executed directly by an acceptance run —
so the pipeline is verified deterministically instead of by waiting overnight to
discover it was broken.

Each stage is idempotent, which is what makes running it every night safe.
Ingestion deduplicates by content hash, classification records a new run, and
labelling skips cases it has already produced.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime, timezone

from evalmine.adapters.jsonl import JsonlSource
from evalmine.adapters.otel import OtelSource
from evalmine.classify.clustering import ClusteringConfig
from evalmine.classify.pipeline import ClassifyPipeline
from evalmine.core.sampling import SamplingMode, SamplingPlan, sample
from evalmine.labeling.pipeline import LabelPipeline
from evalmine.pipeline.ingest import IngestPipeline


@dataclass(frozen=True, slots=True)
class NightlyReport:
    ingested: int
    duplicates: int
    classified: int
    labelled: int
    already_labelled: int
    dataset_size: int
    queued_for_review: int

    def summary(self) -> str:
        return (
            f"ingested {self.ingested} new ({self.duplicates} already seen) | "
            f"classified {self.classified} | labelled {self.labelled} new "
            f"({self.already_labelled} already done) | "
            f"dataset {self.dataset_size} ({self.queued_for_review} awaiting review)"
        )


def run_nightly(
    dsn: str,
    *,
    jsonl: list[str],
    otel: list[str],
    sample_size: int,
    label_limit: int,
    seed: int,
    min_cluster_size: int,
    offline: bool,
) -> NightlyReport:
    from evalmine.classify.difficulty import FixtureAdjudicator, OllamaAdjudicator
    from evalmine.embedding.fixture import HashingEmbedder
    from evalmine.embedding.ollama import OllamaEmbedder
    from evalmine.judge.fixture import FixtureJudge
    from evalmine.judge.ollama import OllamaJudge
    from evalmine.labeling.golden import FixtureGoldenWriter, OllamaGoldenWriter
    from evalmine.labeling.labeler import FixtureLabeler, OllamaLabeler
    from evalmine.store.annotations_postgres import PostgresAnnotationRepository
    from evalmine.store.evalcases_postgres import PostgresEvalCaseRepository
    from evalmine.store.postgres import PostgresLogRepository, apply_migrations

    apply_migrations(dsn)
    logs = PostgresLogRepository(dsn)
    annotations = PostgresAnnotationRepository(dsn)
    cases = PostgresEvalCaseRepository(dsn)

    embedder = HashingEmbedder() if offline else OllamaEmbedder()
    judge = FixtureJudge() if offline else OllamaJudge()
    labeler = FixtureLabeler(runs=3) if offline else OllamaLabeler(runs=3)
    writer = FixtureGoldenWriter() if offline else OllamaGoldenWriter()
    adjudicator = FixtureAdjudicator() if offline else OllamaAdjudicator()

    # 1. Ingest whatever the exporters have written since last time. Content
    #    hashing makes re-reading unchanged files free.
    sources = [JsonlSource(path, synthetic=True) for path in jsonl]
    sources += [OtelSource(path, synthetic=True) for path in otel]
    ingest = IngestPipeline(logs).ingest_all(sources) if sources else None

    # 2. Sample and classify.
    population = [stored.log for stored in logs.query()]
    selected = sample(
        population,
        SamplingPlan(mode=SamplingMode.SIGNAL_BOOSTED, size=sample_size, seed=seed),
    )
    classify = ClassifyPipeline(
        annotations,
        embedder=embedder,
        judge=judge,
        adjudicator=adjudicator,
        clustering=ClusteringConfig(min_cluster_size=min_cluster_size),
    ).classify(selected, seed=seed)

    # 3. Label the classified sample into eval cases, deduplicating against what
    #    is already stored.
    annotated = annotations.annotations(classify.run_id)[:label_limit]
    by_id = {log.log_id: log for log in selected}
    pairs = [
        (by_id[annotation.log_id], annotation)
        for annotation in annotated
        if annotation.log_id in by_id
    ]
    cluster_labels = {
        cluster.cluster_id: cluster.label for cluster in annotations.clusters(classify.run_id)
    }
    label = LabelPipeline(
        cases, labeler=labeler, golden_writer=writer, embedder=embedder
    ).label(pairs, cluster_labels=cluster_labels)

    return NightlyReport(
        ingested=ingest.stored if ingest else 0,
        duplicates=ingest.duplicates if ingest else 0,
        classified=classify.classified,
        labelled=label.produced,
        already_labelled=label.already_present,
        dataset_size=cases.count(),
        queued_for_review=len(cases.review_queue()),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="evalmine-nightly",
        description="Run the whole mining pipeline once: ingest, classify, label, dedup.",
    )
    parser.add_argument("--dsn", default=None)
    parser.add_argument("--jsonl", action="append", default=[])
    parser.add_argument("--otel", action="append", default=[])
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--label-limit", type=int, default=50)
    parser.add_argument("--seed", type=int, default=None, help="defaults to today's date")
    parser.add_argument("--min-cluster-size", type=int, default=5)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="use the deterministic fixtures instead of local models",
    )
    args = parser.parse_args(argv)

    import os

    dsn = args.dsn or os.environ.get("EVALMINE_POSTGRES_DSN")
    if not dsn:
        print("error: pass --dsn or set EVALMINE_POSTGRES_DSN", file=sys.stderr)
        return 2

    # A seed that changes daily: each night samples a different slice of traffic,
    # and each night is still reproducible from its date.
    seed = args.seed if args.seed is not None else int(
        datetime.now(timezone.utc).strftime("%Y%m%d")
    )

    report = run_nightly(
        dsn,
        jsonl=args.jsonl,
        otel=args.otel,
        sample_size=args.sample_size,
        label_limit=args.label_limit,
        seed=seed,
        min_cluster_size=args.min_cluster_size,
        offline=args.offline,
    )
    print(f"nightly (seed {seed})")
    print(f"  {report.summary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
