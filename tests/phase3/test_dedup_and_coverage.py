"""Near-duplicate detection and coverage priority."""

import numpy as np
import pytest

from evalmine.classify.models import NOISE_CLUSTER, Cluster
from evalmine.core.models import SchemaError
from evalmine.embedding.fixture import HashingEmbedder
from evalmine.labeling.coverage import ClusterCoverage, coverage, render_coverage
from evalmine.labeling.dedup import DEFAULT_THRESHOLD, find_near_duplicate

EMBEDDER = HashingEmbedder(dimensions=256)


def embed(text: str) -> np.ndarray:
    return EMBEDDER.embed([text])[0]


class TestNearDuplicate:
    def test_an_identical_case_is_a_duplicate(self):
        vector = embed("How do I reset my password?")
        found = find_near_duplicate(vector, [("existing", vector)])
        assert found is not None and found.case_id == "existing"
        assert found.similarity == pytest.approx(1.0)

    def test_an_unrelated_case_is_not(self):
        found = find_near_duplicate(
            embed("How do I reset my password?"),
            [("existing", embed("sourdough hydration and bulk fermentation"))],
        )
        assert found is None

    def test_a_restatement_is_caught(self):
        # The case dedup exists for: same test, different words.
        first = embed("reset my password reset password account")
        second = embed("reset my password reset password account now")
        found = find_near_duplicate(first, [("existing", second)], threshold=0.9)
        assert found is not None

    def test_the_closest_match_is_returned_not_the_first(self):
        # The reported similarity should be the strongest evidence available,
        # not an artefact of iteration order.
        vector = embed("reset my password")
        near = embed("reset my password now")
        found = find_near_duplicate(
            vector, [("near", near), ("exact", vector)], threshold=0.5
        )
        assert found is not None and found.case_id == "exact"

    def test_an_empty_dataset_has_no_duplicates(self):
        assert find_near_duplicate(embed("anything"), []) is None

    def test_the_threshold_is_applied(self):
        vector, other = embed("reset password"), embed("reset password today")
        assert find_near_duplicate(vector, [("x", other)], threshold=0.99) is None
        assert find_near_duplicate(vector, [("x", other)], threshold=0.1) is not None

    def test_the_default_threshold_is_the_guides(self):
        assert DEFAULT_THRESHOLD == 0.92

    def test_a_differently_shaped_vector_is_skipped_not_compared(self):
        # A case embedded by a different model is not comparable. Comparing
        # anyway would produce a meaningless number rather than an error.
        other = HashingEmbedder(dimensions=64).embed(["reset my password"])[0]
        assert find_near_duplicate(embed("reset my password"), [("x", other)]) is None

    @pytest.mark.parametrize("threshold", [0.0, 1.5, -0.1])
    def test_an_invalid_threshold_is_rejected(self, threshold):
        with pytest.raises(SchemaError):
            find_near_duplicate(embed("x"), [], threshold=threshold)


def clusters_of(*specs) -> list[Cluster]:
    return [
        Cluster(cluster_id=cluster_id, label=label, size=size)
        for cluster_id, label, size in specs
    ]


class TestCoverage:
    def test_it_compares_traffic_share_against_case_share(self):
        rows = coverage(
            clusters_of((0, "password / reset", 80), (1, "invoice / charge", 20)),
            {0: 2, 1: 8},
        )
        by_id = {row.cluster_id: row for row in rows}
        assert by_id[0].traffic_share == pytest.approx(0.8)
        assert by_id[0].case_share == pytest.approx(0.2)
        assert by_id[0].deficit == pytest.approx(0.6)

    def test_the_worst_deficit_comes_first(self):
        # This ordering *is* the generation priority the guide asks for.
        rows = coverage(
            clusters_of((0, "big", 80), (1, "small", 20)), {0: 2, 1: 8}
        )
        assert rows[0].cluster_id == 0

    def test_over_tested_clusters_show_a_negative_deficit(self):
        # Just as much a problem: eval time spent there is time not spent
        # elsewhere.
        rows = coverage(clusters_of((0, "big", 80), (1, "small", 20)), {0: 2, 1: 8})
        assert rows[-1].deficit < 0
        assert rows[-1].is_under_represented is False

    def test_an_untested_cluster_is_flagged(self):
        rows = coverage(clusters_of((0, "tested", 50), (1, "untested", 50)), {0: 10})
        untested = [row for row in rows if row.is_untested]
        assert [row.cluster_id for row in untested] == [1]

    def test_the_noise_cluster_is_included(self):
        # Novel requests are the highest-value eval candidates, so "how much of
        # the novel traffic is tested" must be answerable.
        rows = coverage(
            clusters_of((0, "known", 60), (NOISE_CLUSTER, "novel / unclustered", 40)), {0: 10}
        )
        assert any(row.cluster_id == NOISE_CLUSTER for row in rows)

    def test_an_empty_dataset_does_not_divide_by_zero(self):
        rows = coverage(clusters_of((0, "a", 10)), {})
        assert rows[0].case_share == 0.0
        assert rows[0].is_untested

    def test_no_clusters_yields_no_rows(self):
        assert coverage([], {}) == ()

    def test_ties_are_ordered_by_cluster_id(self):
        rows = coverage(clusters_of((5, "a", 50), (2, "b", 50)), {5: 5, 2: 5})
        assert [row.cluster_id for row in rows] == [2, 5]


class TestRenderCoverage:
    def test_it_shows_shares_and_deficits(self):
        text = render_coverage(coverage(clusters_of((0, "password / reset", 80)), {0: 1}))
        assert "password / reset" in text and "%" in text

    def test_the_noise_cluster_is_labelled_legibly(self):
        from evalmine.classify.naming import NOISE_LABEL

        text = render_coverage(coverage(clusters_of((NOISE_CLUSTER, NOISE_LABEL, 40)), {}))
        assert NOISE_LABEL in text

    def test_a_long_list_is_truncated(self):
        rows = tuple(
            ClusterCoverage(
                cluster_id=index, label=f"c{index}", traffic=1, traffic_share=0.05,
                cases=0, case_share=0.0,
            )
            for index in range(20)
        )
        assert "and 8 more" in render_coverage(rows, limit=12)
