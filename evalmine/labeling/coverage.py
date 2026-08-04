"""Which parts of the traffic the eval dataset actually covers.

The guide asks which clusters are well represented and which need more examples,
and to prioritise generation for the under-represented ones. That is a comparison
of two distributions: how much of the *traffic* a cluster is, against how much of
the *dataset* it is.

The deficit between them is the priority. A cluster carrying 20% of traffic with
4% of the test cases is where the next generation run should go, and a cluster
with the reverse is already over-tested — which is just as much a problem, since
eval time spent there is eval time not spent elsewhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from evalmine.classify.models import Cluster


@dataclass(frozen=True, slots=True)
class ClusterCoverage:
    cluster_id: int
    label: str
    traffic: int
    traffic_share: float
    cases: int
    case_share: float

    @property
    def deficit(self) -> float:
        """How much less of the dataset this cluster is than of the traffic."""
        return self.traffic_share - self.case_share

    @property
    def is_under_represented(self) -> bool:
        return self.deficit > 0.0

    @property
    def is_untested(self) -> bool:
        return self.cases == 0 and self.traffic > 0


def coverage(
    clusters: Sequence[Cluster], cases_per_cluster: Mapping[int, int]
) -> tuple[ClusterCoverage, ...]:
    """Coverage per cluster, worst deficit first — the generation priority order.

    The noise pseudo-cluster is included. Novel requests are the highest-value
    eval candidates in the corpus, so "how much of the novel traffic is tested"
    is a question worth being able to ask.
    """
    total_traffic = sum(cluster.size for cluster in clusters) or 1
    total_cases = sum(cases_per_cluster.values()) or 1
    rows = [
        ClusterCoverage(
            cluster_id=cluster.cluster_id,
            label=cluster.label,
            traffic=cluster.size,
            traffic_share=cluster.size / total_traffic,
            cases=cases_per_cluster.get(cluster.cluster_id, 0),
            case_share=cases_per_cluster.get(cluster.cluster_id, 0) / total_cases,
        )
        for cluster in clusters
    ]
    # Ties broken by cluster id so two runs over the same data agree on order.
    return tuple(sorted(rows, key=lambda row: (-row.deficit, row.cluster_id)))


def render_coverage(rows: Sequence[ClusterCoverage], limit: int = 12) -> str:
    lines = [
        f"  {'cluster':>7}  {'traffic':>8}  {'cases':>7}  {'deficit':>8}  label",
    ]
    for row in rows[:limit]:
        # No fallback label needed: Cluster refuses a blank one, and the namer
        # gives the noise pseudo-cluster its own.
        lines.append(
            f"  {row.cluster_id:>7}  {row.traffic_share:>7.1%}  {row.cases:>7}  "
            f"{row.deficit:>+8.1%}  {row.label}"
        )
    if len(rows) > limit:
        lines.append(f"  ... and {len(rows) - limit} more")
    return "\n".join(lines)
