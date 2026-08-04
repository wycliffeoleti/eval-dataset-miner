"""A deterministic embedder that needs no model and no service.

This is the default for tests, and it is load-bearing rather than a stub. An
embedder returning arbitrary vectors would leave HDBSCAN clustering noise, and
every clustering assertion downstream would be about nothing. So this puts texts
that share vocabulary genuinely close together — the signed feature-hashing
trick, which is what ``sklearn.feature_extraction.text.HashingVectorizer`` does,
implemented here in fifteen lines so the fixture has no configuration to drift.

What it is not: it has no notion of synonymy. "car" and "automobile" are as far
apart as "car" and "invoice". That is fine for testing the machinery and is
exactly why the Ollama embedder exists for the real path.
"""

from __future__ import annotations

import hashlib
import re
from typing import Sequence

import numpy as np

from evalmine.embedding.base import l2_normalise

_TOKEN = re.compile(r"[a-z0-9]+")


class HashingEmbedder:
    def __init__(self, dimensions: int = 256) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self._dimensions = dimensions

    @property
    def name(self) -> str:
        # The width is part of the identity: two widths give different vectors,
        # so they must not share a cache key.
        return f"hashing/{self._dimensions}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self._dimensions), dtype=np.float64)
        for row, text in enumerate(texts):
            for token in _TOKEN.findall(text.lower()):
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:8], "big") % self._dimensions
                # A sign drawn from an independent part of the digest. Without
                # it, unrelated tokens colliding on an index always reinforce
                # each other and every text drifts toward the same vector; with
                # it, collisions cancel on average instead of accumulating.
                sign = 1.0 if digest[8] & 1 else -1.0
                vectors[row, index] += sign
        return l2_normalise(vectors)
