"""Embeddings from a local Ollama model.

Free and local, which is the whole point — the alternative that would have needed
no service pulls in a multi-gigabyte tensor library for one small model.

Vectors are L2-normalised here rather than trusted to arrive that way. Whether a
model returns unit vectors is a property of the model, and the rest of the phase
relies on it: Euclidean distance only stands in for cosine distance on the unit
sphere.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from evalmine.embedding.base import l2_normalise
from evalmine.ollama import OllamaClient, OllamaError

DEFAULT_MODEL = "embeddinggemma"


class OllamaEmbedder:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        client: OllamaClient | None = None,
        batch_size: int = 64,
    ) -> None:
        self._model = model
        self._client = client or OllamaClient()
        self._batch_size = max(1, batch_size)
        self._dimensions: int | None = None

    @property
    def name(self) -> str:
        return f"ollama/{self._model}"

    @property
    def dimensions(self) -> int:
        """Probed from the service on first use.

        Deliberately lazy: constructing an embedder must not require the service
        to be up, or a CLI that merely parses arguments would fail on a laptop
        with Ollama stopped.
        """
        if self._dimensions is None:
            self._dimensions = len(self._client.embed(self._model, ["dimension probe"])[0])
        return self._dimensions

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimensions), dtype=np.float64)

        rows: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            # A model given an empty string may return nothing or an error; a
            # single space embeds harmlessly and keeps the batch aligned with
            # its inputs, which matters because rows are matched back by index.
            rows.extend(self._client.embed(self._model, [text or " " for text in batch]))

        vectors = np.asarray(rows, dtype=np.float64)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise OllamaError(
                f"{self.name} returned {vectors.shape} for {len(texts)} texts"
            )
        self._dimensions = vectors.shape[1]
        return l2_normalise(vectors)
