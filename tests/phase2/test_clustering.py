"""Clustering, naming, and the classification vocabulary."""

import numpy as np
import pytest

from evalmine.classify.clustering import ClusteringConfig, ClusterResult, cluster, reduce
from evalmine.classify.models import (
    NOISE_CLUSTER,
    Annotation,
    AnomalyKind,
    ClassificationRun,
    Cluster,
    Difficulty,
    DifficultySource,
    Polarity,
    QualityVerdict,
)
from evalmine.classify.naming import NOISE_LABEL, name_clusters, tokenize
from evalmine.core.models import SchemaError
from evalmine.embedding.fixture import HashingEmbedder

from datetime import datetime, timezone

UTC = timezone.utc

TOPICS = {
    "support_chat": [
        "how do I reset my password",
        "password reset link expired",
        "cannot reset the password on my account",
        "reset password from settings",
        "the password reset email never arrived",
    ],
    "billing": [
        "why was I charged twice",
        "charged twice on my invoice",
        "duplicate charge on the invoice",
        "invoice shows a double charge",
        "I was charged for an extra invoice",
    ],
    "code_helper": [
        "python loop raises an error",
        "error in my python loop",
        "why does the python loop fail",
        "python raises a loop error",
        "debugging a python loop error",
    ],
}


@pytest.fixture
def corpus() -> tuple[list[str], list[str]]:
    """(texts, true_feature) with each topic repeated to clear min_cluster_size."""
    texts, truth = [], []
    for feature, phrases in TOPICS.items():
        for repeat in range(4):
            for phrase in phrases:
                texts.append(f"{phrase} ticket {repeat}{len(texts)}")
                truth.append(feature)
    return texts, truth


@pytest.fixture
def clustered(corpus):
    texts, truth = corpus
    vectors = HashingEmbedder(dimensions=512).embed(texts)
    return texts, truth, cluster(vectors, ClusteringConfig(min_cluster_size=5))


class TestQualityVerdict:
    def make(self, score: int) -> QualityVerdict:
        return QualityVerdict(
            score=score, helpful=score, accurate=score, complete=score,
            rationale="because", judge_id="fixture/1", prompt_version="v1",
        )

    @pytest.mark.parametrize("score,expected", [
        (5, Polarity.POSITIVE), (4, Polarity.POSITIVE),
        (3, Polarity.NEUTRAL),
        (2, Polarity.NEGATIVE), (1, Polarity.NEGATIVE),
    ])
    def test_polarity_follows_the_score(self, score, expected):
        assert self.make(score).polarity is expected

    @pytest.mark.parametrize("score", [0, 6, -1])
    def test_a_score_outside_one_to_five_is_rejected(self, score):
        with pytest.raises(SchemaError):
            self.make(score)

    def test_the_judge_and_prompt_version_are_required(self):
        # A corpus judged by two models over its lifetime is indistinguishable
        # from a consistently judged one unless every verdict says who made it.
        with pytest.raises(SchemaError):
            QualityVerdict(score=4, helpful=4, accurate=4, complete=4,
                           rationale="r", judge_id="  ", prompt_version="v1")


class TestAnnotation:
    def make(self, **overrides) -> Annotation:
        fields = dict(
            log_id="a" * 64, run_id="run-1", cluster_id=3, cluster_probability=0.9,
            difficulty=Difficulty.SIMPLE, difficulty_source=DifficultySource.FEATURES,
        )
        fields.update(overrides)
        return Annotation(**fields)

    def test_anomalies_are_sorted_and_deduplicated(self):
        # Detector order is an implementation detail. Letting it leak into stored
        # rows would make two runs over identical data differ byte for byte.
        annotation = self.make(anomalies=(
            AnomalyKind.NOVEL, AnomalyKind.CONTENT_FILTERED, AnomalyKind.NOVEL,
        ))
        assert annotation.anomalies == (AnomalyKind.CONTENT_FILTERED, AnomalyKind.NOVEL)

    @pytest.mark.parametrize("probability", [-0.01, 1.01])
    def test_a_probability_outside_zero_to_one_is_rejected(self, probability):
        with pytest.raises(SchemaError):
            self.make(cluster_probability=probability)

    def test_an_unjudged_annotation_is_unscored_not_neutral(self):
        # "Not judged" and "judged as mediocre" must be different, or the review
        # queue cannot tell what still needs looking at.
        assert self.make().polarity is Polarity.UNSCORED

    def test_anomalies_make_it_an_edge_case(self):
        assert self.make().is_edge_case is False
        assert self.make(anomalies=(AnomalyKind.NOVEL,)).is_edge_case is True

    def test_adversarial_is_an_edge_case_even_with_no_anomalies(self):
        assert self.make(difficulty=Difficulty.ADVERSARIAL).is_edge_case is True


class TestClassificationRun:
    def test_a_naive_created_at_is_rejected(self):
        with pytest.raises(SchemaError):
            ClassificationRun(
                run_id="r", created_at=datetime(2026, 8, 1), embedder="e", judge="j",
                prompt_version="v1", min_cluster_size=15, sample_size=200, seed=1,
            )

    def test_min_cluster_size_below_two_is_rejected(self):
        with pytest.raises(SchemaError):
            ClassificationRun(
                run_id="r", created_at=datetime(2026, 8, 1, tzinfo=UTC), embedder="e",
                judge="j", prompt_version="v1", min_cluster_size=1, sample_size=200, seed=1,
            )


class TestClustering:
    def test_it_finds_the_topics(self, clustered):
        _, _, result = clustered
        assert result.n_clusters >= 3

    def test_each_cluster_holds_one_topic(self, clustered):
        # Homogeneity, checked by hand: a cluster mixing billing and code
        # questions would produce an eval category that means nothing.
        texts, truth, result = clustered
        for cluster_id in result.cluster_ids:
            features = {truth[i] for i, label in enumerate(result.labels) if label == cluster_id}
            assert len(features) == 1, f"cluster {cluster_id} mixes {features}"

    def test_noise_is_a_minority(self, clustered):
        _, _, result = clustered
        assert result.noise_rate < 0.35

    def test_it_is_deterministic(self, corpus):
        texts, _ = corpus
        vectors = HashingEmbedder(dimensions=512).embed(texts)
        first = cluster(vectors, ClusteringConfig(min_cluster_size=5))
        second = cluster(vectors, ClusteringConfig(min_cluster_size=5))
        assert np.array_equal(first.labels, second.labels)

    def test_sizes_are_reported_largest_first(self, clustered):
        _, _, result = clustered
        sizes = list(result.sizes().values())
        assert sizes == sorted(sizes, reverse=True)
        assert sum(sizes) + result.noise_count == result.n_points

    def test_probabilities_are_in_range(self, clustered):
        _, _, result = clustered
        assert result.probabilities.min() >= 0.0
        assert result.probabilities.max() <= 1.0


class TestClusteringEdgeCases:
    def test_too_few_points_makes_everything_novel(self):
        # Not an error. "Everything is novel" is both true and actionable; a
        # crash halfway through a nightly run is neither.
        vectors = HashingEmbedder(dimensions=64).embed(["one", "two", "three"])
        result = cluster(vectors, ClusteringConfig(min_cluster_size=15))
        assert result.n_clusters == 0
        assert result.noise_rate == 1.0

    def test_an_empty_corpus_yields_an_empty_result(self):
        result = cluster(np.zeros((0, 64)), ClusteringConfig(min_cluster_size=5))
        assert result.n_points == 0
        assert result.n_clusters == 0
        assert result.noise_rate == 0.0

    def test_byte_identical_texts_degenerate_to_noise(self):
        # HDBSCAN's own behaviour, not this wrapper's: with zero variance there
        # is no range of densities for a cluster to persist over, so the whole
        # set is labelled noise. Recorded rather than worked around because
        # Phase 1 deduplication removes byte-identical records long before
        # clustering sees them -- this state is unreachable through the pipeline.
        vectors = HashingEmbedder(dimensions=64).embed(["same text"] * 30)
        result = cluster(vectors, ClusteringConfig(min_cluster_size=5))
        assert result.noise_rate == 1.0

    def test_mutually_equidistant_points_are_noise_too(self):
        # The same pathology one step out: 30 texts each sharing exactly three
        # tokens with every other are a uniform blob, not a cluster. HDBSCAN
        # keys on *variation* in density, and a regular simplex has none.
        vectors = HashingEmbedder(dimensions=256).embed(
            [f"reset my password ticket {index}" for index in range(30)]
        )
        assert cluster(vectors, ClusteringConfig(min_cluster_size=5)).noise_rate == 1.0

    def test_a_dense_group_clusters_while_scattered_points_become_novel(self):
        # The property NOVEL anomaly detection rests on, and the realistic shape:
        # graded overlap inside the group, nothing shared outside it.
        phrasings = [
            "reset my password", "password reset link", "cannot reset password",
            "password reset email", "reset the account password",
        ]
        dense = [f"{phrasing} case {index}" for index in range(6) for phrasing in phrasings]
        scattered = [
            "quantum chromodynamics lattice gauge theory",
            "sourdough hydration bulk fermentation schedule",
            "narwhal migration patterns across arctic waters",
        ]
        result = cluster(
            HashingEmbedder(dimensions=256).embed(dense + scattered),
            ClusteringConfig(min_cluster_size=5),
        )
        assert result.n_clusters >= 1
        assert all(label != NOISE_CLUSTER for label in result.labels[: len(dense)])
        assert all(label == NOISE_CLUSTER for label in result.labels[len(dense) :])

    def test_a_one_dimensional_array_is_rejected(self):
        with pytest.raises(SchemaError):
            cluster(np.zeros(10), ClusteringConfig())

    def test_min_cluster_size_below_two_is_rejected(self):
        with pytest.raises(SchemaError):
            ClusteringConfig(min_cluster_size=1)


class TestDimensionalityReduction:
    """The defect that only showed up against a real embedding model."""

    @staticmethod
    def high_dimensional_corpus(dimensions=768, per_group=50, signal_dims=5, seed=0):
        # The geometry real sentence embeddings have: the distinction between
        # topics lives in a handful of directions, and the other 763 carry noise
        # of comparable magnitude. Distances then concentrate -- every pair is
        # about equally far apart -- and density means nothing.
        rng = np.random.default_rng(seed)
        blocks, truth = [], []
        for group in range(3):
            block = rng.normal(0, 1.0, size=(per_group, dimensions))
            block[:, group * signal_dims : (group + 1) * signal_dims] += 6.0
            blocks.append(block)
            truth.extend([group] * per_group)
        vectors = np.vstack(blocks)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True), truth

    # The claim that raw 768-dimensional vectors *fail* to cluster is not tested
    # here: synthetic blobs with clean offsets stay separable however many noise
    # dimensions surround them, so this data cannot reproduce the phenomenon.
    # It is established against real embeddings in test_clustering_ollama.py,
    # which is where the evidence actually lives.

    def test_projection_recovers_the_groups(self):
        vectors, truth = self.high_dimensional_corpus()
        result = cluster(vectors, ClusteringConfig(min_cluster_size=10, reduce_dimensions=32))
        assert result.n_clusters >= 3
        assert _homogeneity(truth, result) > 0.8

    def test_projection_is_deterministic(self):
        vectors, _ = self.high_dimensional_corpus()
        config = ClusteringConfig(min_cluster_size=10, reduce_dimensions=32)
        assert np.array_equal(cluster(vectors, config).labels, cluster(vectors, config).labels)

    def test_low_dimensional_input_is_left_alone(self):
        vectors = HashingEmbedder(dimensions=16).embed([f"text {index}" for index in range(80)])
        assert reduce(vectors, 32).shape == vectors.shape

    def test_too_few_samples_to_project_is_left_alone(self):
        # PCA fitted on fewer rows than roughly twice its component count
        # describes sampling noise, not structure.
        vectors = HashingEmbedder(dimensions=512).embed([f"text {i}" for i in range(20)])
        assert reduce(vectors, 32).shape == vectors.shape

    def test_projected_vectors_stay_on_the_unit_sphere(self):
        # Euclidean distance only stands in for cosine distance on unit vectors,
        # which is the assumption HDBSCAN's metric rests on here.
        vectors, _ = self.high_dimensional_corpus()
        assert np.allclose(np.linalg.norm(reduce(vectors, 32), axis=1), 1.0)

    def test_a_reduction_target_below_two_is_rejected(self):
        with pytest.raises(SchemaError):
            ClusteringConfig(reduce_dimensions=1)


def _homogeneity(truth, result) -> float:
    from sklearn.metrics import homogeneity_score

    keep = result.labels != NOISE_CLUSTER
    if not keep.any():
        return 0.0
    return float(homogeneity_score(np.array(truth)[keep], result.labels[keep]))


class TestTokenize:
    def test_structural_words_are_dropped(self):
        assert tokenize("How do I reset the password") == ["reset", "password"]

    def test_case_and_punctuation_are_normalised(self):
        assert tokenize("Reset, PASSWORD!") == ["reset", "password"]

    def test_single_characters_are_dropped(self):
        assert "x" not in tokenize("x marks the spot")


class TestNaming:
    def test_a_label_describes_its_cluster(self, clustered):
        texts, truth, result = clustered
        clusters = name_clusters(texts, result.labels, result.probabilities)
        for cluster_id in result.cluster_ids:
            members = [i for i, label in enumerate(result.labels) if label == cluster_id]
            feature = truth[members[0]]
            label = clusters[cluster_id].label
            expected = {"support_chat": "password", "billing": "invoice", "code_helper": "python"}
            assert expected[feature] in label, f"{feature} cluster labelled {label!r}"

    def test_corpus_wide_filler_is_suppressed_without_a_stopword_list(self, clustered):
        # "ticket" appears in every text in the corpus. Nothing tells the namer
        # it is filler -- the IDF term works it out, which a hand-maintained list
        # never would have for this corpus.
        texts, _, result = clustered
        clusters = name_clusters(texts, result.labels, result.probabilities)
        for cluster_id in result.cluster_ids:
            assert "ticket" not in clusters[cluster_id].terms

    def test_the_noise_pseudo_cluster_is_named_and_kept(self, clustered):
        texts, _, result = clustered
        clusters = name_clusters(texts, result.labels, result.probabilities)
        if result.noise_count:
            assert clusters[NOISE_CLUSTER].label == NOISE_LABEL
            assert clusters[NOISE_CLUSTER].is_noise

    def test_sizes_match_the_clustering(self, clustered):
        texts, _, result = clustered
        clusters = name_clusters(texts, result.labels, result.probabilities)
        assert sum(c.size for c in clusters.values()) == result.n_points

    def test_representatives_are_the_most_typical_members(self, clustered):
        texts, _, result = clustered
        log_ids = [f"{index:064d}" for index in range(len(texts))]
        clusters = name_clusters(
            texts, result.labels, result.probabilities, log_ids=log_ids
        )
        for cluster_id in result.cluster_ids:
            members = {log_ids[i] for i, l in enumerate(result.labels) if l == cluster_id}
            representatives = clusters[cluster_id].representatives
            assert representatives
            assert set(representatives) <= members

    def test_naming_is_deterministic(self, clustered):
        texts, _, result = clustered
        first = name_clusters(texts, result.labels, result.probabilities)
        second = name_clusters(texts, result.labels, result.probabilities)
        assert {k: v.label for k, v in first.items()} == {k: v.label for k, v in second.items()}

    def test_mismatched_lengths_are_rejected(self):
        with pytest.raises(ValueError):
            name_clusters(["a", "b"], np.array([0]))

    def test_a_cluster_with_no_usable_terms_still_gets_a_label(self):
        clusters = name_clusters(["!!!", "???"], np.array([0, 0]))
        assert clusters[0].label
