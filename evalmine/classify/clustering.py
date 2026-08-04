"""HDBSCAN over prompt embeddings.

HDBSCAN rather than k-means because the number of question categories a system
handles is not known in advance — that is the thing being discovered — and
because it has a notion of *noise*. A point that belongs to no cluster is not a
failure to be forced somewhere; it is a novel request, which is precisely the
kind of interaction worth turning into an eval case.

Distance is Euclidean, on deliberately L2-normalised vectors. On the unit sphere
Euclidean distance is a monotonic function of cosine distance, so this clusters
by semantic similarity while using the fast, well-tested default metric.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA

from evalmine.classify.models import NOISE_CLUSTER
from evalmine.core.models import SchemaError
from evalmine.embedding.base import l2_normalise


@dataclass(frozen=True, slots=True)
class ClusteringConfig:
    #: The smallest group that counts as a category rather than a coincidence.
    min_cluster_size: int = 15
    #: How conservative the noise boundary is. ``None`` lets HDBSCAN mirror
    #: min_cluster_size, which is its own recommended default.
    min_samples: int | None = None
    #: Project to this many dimensions before clustering. ``None`` disables it.
    #:
    #: Density clustering needs contrast between near and far distances, and a
    #: 768-dimensional embedding space has almost none: every pair of points is
    #: about equally far apart, so HDBSCAN sees one undifferentiated blob. On a
    #: real 150-prompt sample, clustering the raw vectors found 2 clusters at a
    #: homogeneity of 0.01 against known labels; projecting first found 11 at
    #: 0.78. This is the same reason BERTopic runs UMAP before HDBSCAN — PCA is
    #: the version that needs no extra dependency.
    reduce_dimensions: int | None = 32

    def __post_init__(self) -> None:
        if self.min_cluster_size < 2:
            raise SchemaError("min_cluster_size must be at least 2")
        if self.min_samples is not None and self.min_samples < 1:
            raise SchemaError("min_samples must be at least 1")
        if self.reduce_dimensions is not None and self.reduce_dimensions < 2:
            raise SchemaError("reduce_dimensions must be at least 2")


@dataclass(frozen=True, slots=True)
class ClusterResult:
    labels: np.ndarray
    probabilities: np.ndarray

    @property
    def n_points(self) -> int:
        return int(self.labels.shape[0])

    @property
    def cluster_ids(self) -> tuple[int, ...]:
        return tuple(sorted({int(label) for label in self.labels if label != NOISE_CLUSTER}))

    @property
    def n_clusters(self) -> int:
        return len(self.cluster_ids)

    @property
    def noise_count(self) -> int:
        return int(np.sum(self.labels == NOISE_CLUSTER))

    @property
    def noise_rate(self) -> float:
        return self.noise_count / self.n_points if self.n_points else 0.0

    def sizes(self) -> dict[int, int]:
        """Points per cluster, largest first — the traffic distribution."""
        counts = {
            cluster_id: int(np.sum(self.labels == cluster_id))
            for cluster_id in self.cluster_ids
        }
        return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def reduce(vectors: np.ndarray, target: int | None) -> np.ndarray:
    """Project onto its leading principal components, then re-normalise.

    Skipped when the data is already low-dimensional, or when there are too few
    samples for the projection to mean anything: PCA fitted on fewer rows than
    roughly twice its component count describes sampling noise rather than
    structure. Deterministic — a fixed ``random_state`` so two runs over the same
    corpus cluster identically.
    """
    samples, features = vectors.shape
    if target is None or features <= target or samples < target * 2:
        return vectors
    projected = PCA(n_components=target, random_state=0).fit_transform(vectors)
    # Back onto the unit sphere so Euclidean distance keeps standing in for
    # cosine distance, which is the assumption HDBSCAN's metric rests on here.
    return l2_normalise(projected)


def cluster(vectors: np.ndarray, config: ClusteringConfig = ClusteringConfig()) -> ClusterResult:
    if vectors.ndim != 2:
        raise SchemaError(f"expected a 2-D array of vectors, got shape {vectors.shape}")

    # Too few points for any group to reach min_cluster_size. HDBSCAN raises on
    # some of these shapes; answering "everything is novel" is both true and the
    # thing the caller can actually act on.
    if vectors.shape[0] < config.min_cluster_size or vectors.shape[0] < 2:
        return ClusterResult(
            labels=np.full(vectors.shape[0], NOISE_CLUSTER, dtype=int),
            probabilities=np.zeros(vectors.shape[0], dtype=float),
        )

    vectors = reduce(vectors, config.reduce_dimensions)
    model = HDBSCAN(
        min_cluster_size=config.min_cluster_size,
        min_samples=config.min_samples,
        metric="euclidean",
        # Pinned rather than left to the default, which flips in scikit-learn
        # 1.10. Letting it flip would silently change whether the caller's array
        # is mutated in place.
        copy=True,
    )
    labels = model.fit_predict(vectors)
    return ClusterResult(
        labels=labels.astype(int),
        probabilities=np.asarray(model.probabilities_, dtype=float),
    )
