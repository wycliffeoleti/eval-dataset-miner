"""The real embedder, against a live local model.

Skipped unless Ollama answers. These assert the contract the fixture embedder
also satisfies, so swapping one for the other cannot surprise the clustering
layer.
"""

import numpy as np
import pytest

from evalmine.embedding.base import Embedder, cosine_similarity
from evalmine.embedding.ollama import OllamaEmbedder
from evalmine.ollama import OllamaClient, OllamaError

pytestmark = pytest.mark.ollama


@pytest.fixture(scope="module")
def embedder():
    client = OllamaClient(timeout=300.0)
    if not client.available():
        pytest.skip("no Ollama service on 127.0.0.1:11434")
    if not any(name.startswith("embeddinggemma") for name in client.models()):
        pytest.skip("embeddinggemma is not pulled")
    return OllamaEmbedder(client=client)


class TestContract:
    def test_it_satisfies_the_protocol(self, embedder):
        assert isinstance(embedder, Embedder)

    def test_constructing_one_does_not_require_the_service(self):
        # A CLI that merely parses arguments must not fail on a machine with
        # Ollama stopped; dimensions are probed lazily for exactly this reason.
        OllamaEmbedder(client=OllamaClient(host="http://127.0.0.1:1"))

    def test_vectors_are_unit_length(self, embedder):
        vectors = embedder.embed(["reset my password", "invoice charged twice"])
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)

    def test_shape_matches_declared_dimensions(self, embedder):
        vectors = embedder.embed(["one", "two", "three"])
        assert vectors.shape == (3, embedder.dimensions)

    def test_an_empty_batch_returns_the_right_shape(self, embedder):
        assert embedder.embed([]).shape == (0, embedder.dimensions)

    def test_an_empty_string_does_not_break_batch_alignment(self, embedder):
        # Rows are matched back to logs by index. A model that drops or errors on
        # an empty input would silently shift every subsequent annotation onto
        # the wrong record.
        vectors = embedder.embed(["reset my password", "", "invoice"])
        assert vectors.shape[0] == 3
        assert not np.isnan(vectors).any()

    def test_batching_does_not_change_the_result(self, embedder):
        texts = [f"question number {index} about billing" for index in range(5)]
        one_batch = OllamaEmbedder(client=embedder._client, batch_size=99).embed(texts)
        many_batches = OllamaEmbedder(client=embedder._client, batch_size=2).embed(texts)
        assert np.allclose(one_batch, many_batches, atol=1e-6)


class TestSemantics:
    def test_a_real_model_understands_paraphrase(self, embedder):
        # The thing the fixture embedder cannot do: no shared vocabulary beyond
        # stopwords, yet the two should still be closer than either is to an
        # unrelated sentence.
        reset, paraphrase, unrelated = embedder.embed(
            [
                "How do I reset my password?",
                "I forgot my login credentials and need to set new ones.",
                "What is the capital of Portugal?",
            ]
        )
        assert cosine_similarity(reset, paraphrase) > cosine_similarity(reset, unrelated)


class TestFailures:
    def test_an_unreachable_service_raises_a_typed_error(self):
        embedder = OllamaEmbedder(client=OllamaClient(host="http://127.0.0.1:1", attempts=1))
        with pytest.raises(OllamaError):
            embedder.embed(["anything"])

    def test_an_unknown_model_raises_a_typed_error(self, embedder):
        with pytest.raises(OllamaError):
            OllamaEmbedder(model="no-such-model", client=embedder._client).embed(["x"])
