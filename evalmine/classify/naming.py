"""Naming clusters from their own contents, with no model.

Class-based TF-IDF: treat each cluster as one document, score every term by how
often it appears *in that cluster* against how many clusters use it at all, and
take the top few. "password / reset / security" is a better label than "Cluster
3", costs nothing, and is reproducible.

The IDF term is what makes this work without a stopword list. Filler vocabulary —
"the", "how", and equally the corpus-wide boilerplate a hand-written list would
never think to include, like "ticket" or "plan" — appears in every cluster and is
suppressed automatically. A maintained stopword list is a maintenance burden that
is always slightly wrong for the corpus in front of it.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Mapping, Sequence

import numpy as np

from evalmine.classify.models import NOISE_CLUSTER, Cluster

_TOKEN = re.compile(r"[a-z][a-z0-9]{1,}")

#: Terms carrying no topical information in any corpus. Kept deliberately tiny:
#: IDF does the real work, and a long list starts making topical decisions.
_STRUCTURAL = frozenset(
    """a an and are as at be but by can do does for from had has have how i if in
    is it me my not of on or please that the their there they this to was what
    when where which who why will with you your""".split()
)

NOISE_LABEL = "novel / unclustered"


def tokenize(text: str) -> list[str]:
    return [token for token in _TOKEN.findall(text.lower()) if token not in _STRUCTURAL]


def name_clusters(
    texts: Sequence[str],
    labels: np.ndarray,
    probabilities: np.ndarray | None = None,
    *,
    log_ids: Sequence[str] | None = None,
    terms_per_cluster: int = 3,
    representatives_per_cluster: int = 3,
) -> dict[int, Cluster]:
    """Build a :class:`Cluster` per label, including the noise pseudo-cluster."""
    if len(texts) != len(labels):
        raise ValueError(f"got {len(texts)} texts for {len(labels)} labels")

    grouped: dict[int, list[int]] = {}
    for position, label in enumerate(labels):
        grouped.setdefault(int(label), []).append(position)

    counts = {
        cluster_id: Counter(token for index in members for token in tokenize(texts[index]))
        for cluster_id, members in grouped.items()
    }
    real_clusters = [cluster_id for cluster_id in counts if cluster_id != NOISE_CLUSTER]
    document_frequency: Counter[str] = Counter()
    for cluster_id in real_clusters:
        document_frequency.update(counts[cluster_id].keys())

    clusters: dict[int, Cluster] = {}
    for cluster_id, members in grouped.items():
        terms = ()
        if cluster_id != NOISE_CLUSTER:
            terms = _top_terms(
                counts[cluster_id], document_frequency, len(real_clusters), terms_per_cluster
            )
        clusters[cluster_id] = Cluster(
            cluster_id=cluster_id,
            label=NOISE_LABEL if cluster_id == NOISE_CLUSTER else (" / ".join(terms) or "unnamed"),
            size=len(members),
            terms=terms,
            representatives=_representatives(
                members, probabilities, log_ids, representatives_per_cluster
            ),
        )
    return dict(sorted(clusters.items()))


def _top_terms(
    counts: Mapping[str, int],
    document_frequency: Mapping[str, int],
    n_clusters: int,
    limit: int,
) -> tuple[str, ...]:
    total = sum(counts.values()) or 1
    scored = [
        (
            (count / total) * math.log(1 + n_clusters / document_frequency.get(term, 1)),
            term,
        )
        for term, count in counts.items()
    ]
    # Ties broken alphabetically so a label never depends on dictionary order.
    scored.sort(key=lambda item: (-item[0], item[1]))
    return tuple(term for _, term in scored[:limit])


def _representatives(
    members: Sequence[int],
    probabilities: np.ndarray | None,
    log_ids: Sequence[str] | None,
    limit: int,
) -> tuple[str, ...]:
    """The most typical members, by membership probability.

    These are what a reviewer reads to decide whether a label is right, so they
    should be the cluster's centre rather than its edge.
    """
    if log_ids is None:
        return ()
    ordered = sorted(
        members,
        key=lambda index: (
            -(float(probabilities[index]) if probabilities is not None else 0.0),
            log_ids[index],
        ),
    )
    return tuple(log_ids[index] for index in ordered[:limit])
