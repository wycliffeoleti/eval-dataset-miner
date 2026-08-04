"""Embedders.

The fixture embedder is load-bearing for the whole phase. If it returned
arbitrary vectors, HDBSCAN would be clustering noise and every clustering
assertion downstream would be about nothing. So it has to put semantically
related texts genuinely close together, deterministically, with no service.
"""

import numpy as np
import pytest

from evalmine.embedding.base import Embedder, cosine_similarity, l2_normalise
from evalmine.embedding.fixture import HashingEmbedder

RESET = "How do I reset my password?"
RESET_ALT = "How can I reset the password on my account?"
BILLING = "Why was I charged twice for the Team plan?"


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder(dimensions=256)


class TestNormalisation:
    def test_vectors_come_back_unit_length(self):
        vectors = l2_normalise(np.array([[3.0, 4.0], [1.0, 0.0]]))
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)

    def test_a_zero_vector_survives_normalisation(self):
        # A text with no usable tokens hashes to all zeros. Dividing by its norm
        # would produce NaN and poison the entire distance matrix, taking the
        # clustering of every other record down with it.
        vectors = l2_normalise(np.array([[0.0, 0.0]]))
        assert not np.isnan(vectors).any()

    def test_cosine_of_identical_vectors_is_one(self):
        vector = l2_normalise(np.array([[1.0, 2.0, 3.0]]))[0]
        assert cosine_similarity(vector, vector) == pytest.approx(1.0)

    def test_cosine_of_orthogonal_vectors_is_zero(self):
        assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0)


class TestHashingEmbedderContract:
    def test_it_satisfies_the_protocol(self, embedder):
        assert isinstance(embedder, Embedder)

    def test_shape_matches_the_declared_dimensions(self, embedder):
        vectors = embedder.embed([RESET, BILLING])
        assert vectors.shape == (2, embedder.dimensions)

    def test_output_is_unit_length(self, embedder):
        norms = np.linalg.norm(embedder.embed([RESET, BILLING]), axis=1)
        assert np.allclose(norms, 1.0)

    def test_an_empty_batch_returns_an_empty_array_with_the_right_width(self, embedder):
        assert embedder.embed([]).shape == (0, embedder.dimensions)

    def test_the_name_identifies_the_configuration(self, embedder):
        # The name is stored on a classification run and used as a cache key.
        # Two embedders producing different vectors must not share one.
        assert embedder.name != HashingEmbedder(dimensions=64).name


class TestDeterminism:
    def test_the_same_text_always_gives_the_same_vector(self, embedder):
        assert np.array_equal(embedder.embed([RESET]), embedder.embed([RESET]))

    def test_two_instances_agree(self):
        assert np.array_equal(
            HashingEmbedder(dimensions=128).embed([RESET]),
            HashingEmbedder(dimensions=128).embed([RESET]),
        )

    def test_position_in_the_batch_does_not_change_a_vector(self, embedder):
        alone = embedder.embed([BILLING])[0]
        in_batch = embedder.embed([RESET, BILLING, RESET_ALT])[1]
        assert np.allclose(alone, in_batch)


class TestSemanticStructure:
    """The properties that make clustering tests mean something."""

    def test_texts_sharing_vocabulary_are_closer_than_texts_that_do_not(self, embedder):
        reset, reset_alt, billing = embedder.embed([RESET, RESET_ALT, BILLING])
        assert cosine_similarity(reset, reset_alt) > cosine_similarity(reset, billing)

    def test_word_order_does_not_matter(self, embedder):
        # A bag-of-tokens model by construction. Stated as a test so the property
        # is a decision on the record rather than an accident of implementation.
        first, second = embedder.embed(["alpha beta gamma", "gamma alpha beta"])
        assert np.allclose(first, second)

    def test_case_and_punctuation_are_ignored(self, embedder):
        first, second = embedder.embed(["Reset my PASSWORD!", "reset my password"])
        assert cosine_similarity(first, second) == pytest.approx(1.0)

    def test_unrelated_texts_are_far_apart(self, embedder):
        first, second = embedder.embed(["quantum chromodynamics lattice", "invoice VAT receipt"])
        assert cosine_similarity(first, second) < 0.2

    def test_a_text_with_no_tokens_does_not_produce_nan(self, embedder):
        vectors = embedder.embed(["!!! ???", RESET])
        assert not np.isnan(vectors).any()

    def test_repeated_words_increase_weight_without_breaking_normalisation(self, embedder):
        vectors = embedder.embed(["password password password", "password"])
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
        assert cosine_similarity(vectors[0], vectors[1]) == pytest.approx(1.0)


class TestClusterability:
    def test_three_topics_separate_cleanly(self, embedder):
        # The end-to-end property the fixture exists for: given three groups of
        # texts on distinct topics, within-group similarity must beat
        # between-group similarity for every pair. Without this, HDBSCAN has
        # nothing to find and the clustering suite proves nothing.
        groups = [
            ["reset my password", "password reset link", "cannot reset password"],
            ["charged twice invoice", "invoice charged wrongly", "double invoice charge"],
            ["python loop error", "loop raises python error", "python error in loop"],
        ]
        vectors = embedder.embed([text for group in groups for text in group])
        within, between = [], []
        for i, first in enumerate(vectors):
            for j, second in enumerate(vectors):
                if i >= j:
                    continue
                target = within if i // 3 == j // 3 else between
                target.append(cosine_similarity(first, second))
        assert min(within) > max(between)
