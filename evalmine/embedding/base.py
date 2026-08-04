"""The seam between "how text becomes vectors" and everything that uses them.

Clustering, naming, and anomaly detection all take vectors and never ask where
they came from. That is what lets the whole phase be tested against a
deterministic fixture embedder with no service running, and then run against a
real model by swapping one object.

Every embedder returns **L2-normalised** vectors. On the unit sphere, Euclidean
distance is a monotonic function of cosine distance, so HDBSCAN can use its fast
default metric and still be clustering by semantic similarity.
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

import numpy as np


@runtime_checkable
class Embedder(Protocol):
    @property
    def name(self) -> str:
        """Identifies the model *and its configuration*.

        Stored on every classification run and used as a cache key. Two
        embedders that produce different vectors must never share a name.
        """
        ...

    @property
    def dimensions(self) -> int:
        ...

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return an ``(len(texts), dimensions)`` array of unit vectors."""
        ...


def l2_normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    # A text with no usable tokens hashes to all zeros. Dividing by that norm
    # yields NaN, and a single NaN row poisons the whole distance matrix -- it
    # would take the clustering of every other record down with it.
    norms[norms == 0] = 1.0
    return vectors / norms


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator == 0:
        return 0.0
    return float(np.dot(first, second) / denominator)
