"""Clustering against real embeddings.

The one claim that cannot be made with synthetic vectors: that raw
high-dimensional sentence embeddings resist density clustering, and that
projecting first fixes it. Synthetic blobs with clean offsets stay separable no
matter how many noise dimensions surround them, so only real embeddings show the
distance concentration that broke the first acceptance run.
"""

import numpy as np
import pytest
from sklearn.metrics import homogeneity_score

from evalmine.classify.clustering import ClusteringConfig, cluster
from evalmine.classify.models import NOISE_CLUSTER
from evalmine.core.sampling import SamplingMode, SamplingPlan, sample
from evalmine.core.validation import Accepted, normalize
from evalmine.embedding.ollama import OllamaEmbedder
from evalmine.fixtures.generator import TrafficSpec, generate
from evalmine.ollama import OllamaClient

pytestmark = pytest.mark.ollama

SAMPLE = 200


@pytest.fixture(scope="module")
def embedded():
    client = OllamaClient(timeout=300.0)
    if not client.available():
        pytest.skip("no Ollama service on 127.0.0.1:11434")
    if not any(name.startswith("embeddinggemma") for name in client.models()):
        pytest.skip("embeddinggemma is not pulled")

    records = generate(TrafficSpec(count=SAMPLE, seed=4242))
    prompts = [record["user_prompt"] for record in records]
    truth = [record["feature"] for record in records]
    return OllamaEmbedder(client=client).embed(prompts), truth


def score(vectors, truth, **config) -> tuple[int, float, float]:
    result = cluster(vectors, ClusteringConfig(min_cluster_size=5, **config))
    keep = result.labels != NOISE_CLUSTER
    homogeneity = (
        float(homogeneity_score(np.array(truth)[keep], result.labels[keep]))
        if keep.any()
        else 0.0
    )
    return result.n_clusters, homogeneity, result.noise_rate


class TestDimensionalityOnRealEmbeddings:
    def test_embeddings_are_high_dimensional(self, embedded):
        vectors, _ = embedded
        assert vectors.shape[1] >= 256

    def test_distances_concentrate(self, embedded):
        # The mechanism behind the failure: with every pair roughly equally far
        # apart there is no density contrast for HDBSCAN to work with.
        vectors, _ = embedded
        distances = np.linalg.norm(vectors[:, None, :] - vectors[None, :, :], axis=-1)
        off_diagonal = distances[~np.eye(len(distances), dtype=bool)]
        assert off_diagonal.mean() / off_diagonal.max() > 0.7

    def test_the_default_configuration_recovers_the_features(self, embedded):
        # What the acceptance run asserts, at unit-test scale.
        vectors, truth = embedded
        clusters, homogeneity, noise = score(vectors, truth)
        assert clusters >= 3, f"only {clusters} clusters"
        assert homogeneity > 0.6, f"homogeneity {homogeneity:.3f}"
        assert noise < 0.6, f"noise rate {noise:.1%}"

    def test_it_survives_the_sample_shape_that_broke_raw_clustering(self, embedded):
        # Projection is not uniformly more accurate than clustering the raw
        # vectors -- on an unfiltered sample raw sometimes scores higher. What it
        # is, is *robust*. A signal-boosted sample is dominated by failures and
        # rephrased retries, whose prompts share far more surface than ordinary
        # traffic; clustering those raw collapsed to 2 clusters at a homogeneity
        # of 0.01, while projecting held at 0.78. The nightly pipeline needs the
        # floor, not the best case, so the default projects.
        client = OllamaClient(timeout=300.0)
        records = generate(TrafficSpec(count=1500, seed=99))
        logs = []
        for record in records:
            outcome = normalize(record, source="x", synthetic=True)
            if isinstance(outcome, Accepted):
                logs.append(outcome.log)
        selected = sample(
            logs, SamplingPlan(mode=SamplingMode.SIGNAL_BOOSTED, size=150, seed=42)
        )
        vectors = OllamaEmbedder(client=client).embed([log.user_prompt for log in selected])
        truth = [log.feature for log in selected]

        clusters, homogeneity, _ = score(vectors, truth)
        assert clusters >= 3, f"only {clusters} clusters"
        assert homogeneity > 0.6, f"homogeneity {homogeneity:.3f}"

    def test_clustering_real_embeddings_is_deterministic(self, embedded):
        vectors, _ = embedded
        config = ClusteringConfig(min_cluster_size=5)
        assert np.array_equal(cluster(vectors, config).labels, cluster(vectors, config).labels)
