"""The annotation repository contract.

Every test body runs against both implementations. The PostgreSQL half is skipped
unless EVALMINE_TEST_POSTGRES_DSN names a reachable database, so the default run
needs no services.
"""

import os
from datetime import datetime, timedelta, timezone

import pytest

from evalmine.classify.models import (
    Annotation,
    AnomalyKind,
    ClassificationRun,
    Cluster,
    Difficulty,
    DifficultySource,
    Polarity,
    QualityVerdict,
)
from evalmine.store.annotations import RunNotFound
from evalmine.store.annotations_memory import MemoryAnnotationRepository

from .conftest import make_log

UTC = timezone.utc
NOW = datetime(2026, 8, 4, 3, 0, tzinfo=UTC)
DSN = os.environ.get("EVALMINE_TEST_POSTGRES_DSN")
RUN_ID = "run-alpha"


def a_run(run_id: str = RUN_ID, **overrides) -> ClassificationRun:
    fields = dict(
        run_id=run_id, created_at=NOW, embedder="hashing/256", judge="fixture",
        prompt_version="fixture/1", min_cluster_size=15, sample_size=200, seed=42,
    )
    fields.update(overrides)
    return ClassificationRun(**fields)


def a_verdict(score: int = 4) -> QualityVerdict:
    return QualityVerdict(
        score=score, helpful=score, accurate=score, complete=score,
        rationale="because", judge_id="fixture", prompt_version="fixture/1",
    )


def an_annotation(index: int = 0, **overrides) -> Annotation:
    fields = dict(
        run_id=RUN_ID, log_id=f"{index:064d}", cluster_id=1, cluster_probability=0.9,
        difficulty=Difficulty.SIMPLE, difficulty_source=DifficultySource.FEATURES,
    )
    fields.update(overrides)
    return Annotation(**fields)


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
        return MemoryAnnotationRepository()

    import psycopg

    from evalmine.store.annotations_postgres import PostgresAnnotationRepository
    from evalmine.store.memory import MemoryLogRepository  # noqa: F401  (parity import)
    from evalmine.store.postgres import PostgresLogRepository, apply_migrations

    apply_migrations(DSN)
    with psycopg.connect(DSN, autocommit=True) as connection:
        connection.execute("TRUNCATE annotations, clusters, judgements, classification_runs")
        connection.execute("TRUNCATE interaction_logs CASCADE")
    # Annotations reference logs by foreign key, so the logs have to exist.
    PostgresLogRepository(DSN).add_many(
        [make_log(index) for index in range(30)], first_seen_at=NOW
    )
    return PostgresAnnotationRepository(DSN)


class TestRuns:
    def test_a_run_round_trips(self, repository):
        run = a_run()
        repository.start_run(run)
        assert repository.get_run(RUN_ID) == run

    def test_an_unknown_run_is_none(self, repository):
        assert repository.get_run("nope") is None

    def test_the_latest_run_is_the_newest(self, repository):
        repository.start_run(a_run("old", created_at=NOW - timedelta(days=1)))
        repository.start_run(a_run("new", created_at=NOW))
        latest = repository.latest_run()
        assert latest is not None and latest.run_id == "new"

    def test_latest_run_of_an_empty_store_is_none(self, repository):
        assert repository.latest_run() is None

    def test_every_parameter_that_changes_the_output_is_stored(self, repository):
        # A run whose embedder is unrecorded cannot be compared with any other
        # run, which makes its annotations un-poolable.
        run = a_run(embedder="ollama/embeddinggemma", judge="ollama/nemotron-3-nano:4b",
                    prompt_version="quality/1", min_cluster_size=20, seed=7,
                    sampling_mode="stratified")
        repository.start_run(run)
        assert repository.get_run(RUN_ID) == run


class TestClusters:
    def test_clusters_round_trip(self, repository):
        repository.start_run(a_run())
        clusters = [
            Cluster(cluster_id=0, label="password / reset", size=40,
                    terms=("password", "reset"), representatives=(f"{1:064d}",)),
            Cluster(cluster_id=-1, label="novel / unclustered", size=5),
        ]
        repository.save_clusters(RUN_ID, clusters)
        assert repository.clusters(RUN_ID) == sorted(clusters, key=lambda c: c.cluster_id)

    def test_the_noise_pseudo_cluster_is_stored_like_any_other(self, repository):
        repository.start_run(a_run())
        repository.save_clusters(RUN_ID, [Cluster(cluster_id=-1, label="novel", size=3)])
        assert repository.clusters(RUN_ID)[0].is_noise

    def test_saving_against_an_unknown_run_is_refused(self, repository):
        with pytest.raises(RunNotFound):
            repository.save_clusters("ghost", [Cluster(cluster_id=0, label="x", size=1)])

    def test_re_saving_a_cluster_replaces_it(self, repository):
        repository.start_run(a_run())
        repository.save_clusters(RUN_ID, [Cluster(cluster_id=0, label="first", size=1)])
        repository.save_clusters(RUN_ID, [Cluster(cluster_id=0, label="second", size=2)])
        assert [c.label for c in repository.clusters(RUN_ID)] == ["second"]


class TestAnnotations:
    def test_an_annotation_round_trips_with_every_field(self, repository):
        repository.start_run(a_run())
        annotation = an_annotation(
            3,
            cluster_id=7,
            cluster_probability=0.42,
            difficulty=Difficulty.HARD,
            difficulty_source=DifficultySource.JUDGE,
            anomalies=(AnomalyKind.NOVEL, AnomalyKind.REPHRASE_RETRY),
            quality=a_verdict(2),
        )
        repository.save_annotations([annotation])
        assert repository.annotations(RUN_ID) == [annotation]

    def test_an_unjudged_annotation_round_trips_as_unscored(self, repository):
        # "Not judged" and "judged as mediocre" are different facts. A store that
        # collapsed them would leave the review queue nothing to work from.
        repository.start_run(a_run())
        repository.save_annotations([an_annotation(1)])
        stored = repository.annotations(RUN_ID)[0]
        assert stored.quality is None and stored.polarity is Polarity.UNSCORED

    def test_annotations_against_an_unknown_run_are_refused(self, repository):
        with pytest.raises(RunNotFound):
            repository.save_annotations([an_annotation(1, run_id="ghost")])

    def test_a_batch_is_refused_whole(self, repository):
        repository.start_run(a_run())
        with pytest.raises(RunNotFound):
            repository.save_annotations([an_annotation(1), an_annotation(2, run_id="ghost")])
        assert repository.annotations(RUN_ID) == []

    def test_re_annotating_within_a_run_replaces(self, repository):
        # A run is one pass over the sample, so a second write for the same log
        # is a correction rather than a second opinion.
        repository.start_run(a_run())
        repository.save_annotations([an_annotation(1, difficulty=Difficulty.SIMPLE)])
        repository.save_annotations([an_annotation(1, difficulty=Difficulty.HARD)])
        stored = repository.annotations(RUN_ID)
        assert len(stored) == 1 and stored[0].difficulty is Difficulty.HARD

    def test_two_runs_annotate_the_same_log_independently(self, repository):
        # The reason runs are versioned at all: cluster ids are only meaningful
        # inside the run that assigned them.
        repository.start_run(a_run("first"))
        repository.start_run(a_run("second"))
        repository.save_annotations([an_annotation(1, run_id="first", cluster_id=3)])
        repository.save_annotations([an_annotation(1, run_id="second", cluster_id=9)])
        assert repository.annotations("first")[0].cluster_id == 3
        assert repository.annotations("second")[0].cluster_id == 9

    def test_results_are_ordered_by_log_id(self, repository):
        repository.start_run(a_run())
        repository.save_annotations([an_annotation(index) for index in (5, 1, 3)])
        ids = [annotation.log_id for annotation in repository.annotations(RUN_ID)]
        assert ids == sorted(ids)

    def test_an_empty_batch_is_accepted(self, repository):
        repository.start_run(a_run())
        assert repository.save_annotations([]) == 0


class TestAnnotationFilters:
    @pytest.fixture
    def populated(self, repository):
        repository.start_run(a_run())
        repository.save_annotations([
            an_annotation(1, cluster_id=1, difficulty=Difficulty.SIMPLE),
            an_annotation(2, cluster_id=1, difficulty=Difficulty.HARD,
                          anomalies=(AnomalyKind.NOVEL,)),
            an_annotation(3, cluster_id=2, difficulty=Difficulty.ADVERSARIAL),
            an_annotation(4, cluster_id=2, difficulty=Difficulty.MODERATE),
        ])
        return repository

    def test_filter_by_cluster(self, populated):
        assert len(populated.annotations(RUN_ID, cluster_id=1)) == 2

    def test_filter_by_difficulty(self, populated):
        assert len(populated.annotations(RUN_ID, difficulty=Difficulty.HARD)) == 1

    def test_edge_cases_include_anomalies_and_adversarial(self, populated):
        found = populated.annotations(RUN_ID, edge_cases_only=True)
        assert {annotation.log_id for annotation in found} == {f"{2:064d}", f"{3:064d}"}

    def test_filters_combine(self, populated):
        found = populated.annotations(RUN_ID, cluster_id=2, difficulty=Difficulty.ADVERSARIAL)
        assert len(found) == 1


class TestSummary:
    def test_it_counts_what_a_report_needs(self, repository):
        repository.start_run(a_run())
        repository.save_annotations([
            an_annotation(1, difficulty=Difficulty.SIMPLE, quality=a_verdict(5)),
            an_annotation(2, difficulty=Difficulty.SIMPLE, quality=a_verdict(1)),
            an_annotation(3, difficulty=Difficulty.ADVERSARIAL),
            an_annotation(4, difficulty=Difficulty.HARD, anomalies=(AnomalyKind.NOVEL,),
                          quality=a_verdict(3)),
        ])
        summary = repository.summarise(RUN_ID)
        assert summary.annotated == 4
        assert summary.judged == 3
        assert summary.edge_cases == 2
        assert dict(summary.by_difficulty) == {"simple": 2, "adversarial": 1, "hard": 1}
        assert dict(summary.by_polarity) == {
            "positive": 1, "negative": 1, "neutral": 1, "unscored": 1
        }
        assert dict(summary.by_anomaly) == {"novel": 1}

    def test_an_empty_run_summarises_to_zeroes(self, repository):
        repository.start_run(a_run())
        summary = repository.summarise(RUN_ID)
        assert summary.annotated == 0 and summary.by_difficulty == ()

    def test_summarising_an_unknown_run_is_refused(self, repository):
        with pytest.raises(RunNotFound):
            repository.summarise("ghost")


class TestJudgementCache:
    def test_a_verdict_round_trips(self, repository):
        repository.cache_verdict(f"{1:064d}", a_verdict(4), at=NOW)
        assert repository.cached_verdict(f"{1:064d}", "fixture", "fixture/1") == a_verdict(4)

    def test_a_miss_is_none(self, repository):
        assert repository.cached_verdict(f"{1:064d}", "fixture", "fixture/1") is None

    def test_the_cache_is_not_scoped_to_a_run(self, repository):
        # A verdict is a function of the interaction, the judge and the prompt --
        # none of which a run changes. Re-classifying the same corpus must cost
        # no inference.
        repository.cache_verdict(f"{1:064d}", a_verdict(4), at=NOW)
        repository.start_run(a_run("later", created_at=NOW + timedelta(days=1)))
        assert repository.cached_verdict(f"{1:064d}", "fixture", "fixture/1") is not None

    def test_a_different_judge_is_a_different_judgement(self, repository):
        repository.cache_verdict(f"{1:064d}", a_verdict(4), at=NOW)
        assert repository.cached_verdict(f"{1:064d}", "ollama/other", "fixture/1") is None

    def test_a_different_prompt_version_is_a_different_judgement(self, repository):
        # The prompt is the instrument. Serving a verdict from the old wording
        # for a new one would silently mix two measurement scales.
        repository.cache_verdict(f"{1:064d}", a_verdict(4), at=NOW)
        assert repository.cached_verdict(f"{1:064d}", "fixture", "quality/9") is None

    def test_caching_twice_keeps_the_first(self, repository):
        repository.cache_verdict(f"{1:064d}", a_verdict(4), at=NOW)
        repository.cache_verdict(f"{1:064d}", a_verdict(1), at=NOW + timedelta(hours=1))
        cached = repository.cached_verdict(f"{1:064d}", "fixture", "fixture/1")
        assert cached is not None and cached.score == 4
