"""Measure a stored classification run against the generator's ground truth.

The generator records each record's true `feature`, so clustering quality here is
a number rather than a look at a scatter plot.

The metric is **homogeneity**, not adjusted Rand index. Good clustering is
expected to split a feature into several template-level clusters — the guide asks
for "the natural categories of questions your system handles", which is
finer-grained than the six app features. ARI penalises that splitting and would
score a correct result badly. Homogeneity asks only "does each cluster contain a
single feature", which is the property that matters. ARI and completeness are
printed for information and not asserted on.
"""

from __future__ import annotations

import argparse
import json
import sys

import psycopg
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
)

from evalmine.classify.models import NOISE_CLUSTER


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsn", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    with psycopg.connect(args.dsn, autocommit=True) as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT l.feature, a.cluster_id, a.difficulty, a.anomalies, a.quality, l.user_prompt
            FROM annotations a
            JOIN interaction_logs l ON l.log_id = a.log_id
            WHERE a.run_id = %s
            """,
            (args.run_id,),
        )
        rows = cursor.fetchall()

    if not rows:
        print(json.dumps({"error": "no annotations for that run"}))
        return 1

    features = [row[0] for row in rows]
    clusters = [row[1] for row in rows]
    clustered = [(f, c) for f, c in zip(features, clusters) if c != NOISE_CLUSTER]

    metrics = {
        "annotated": len(rows),
        "distinct_features": len(set(features)),
        "clusters": len({c for c in clusters if c != NOISE_CLUSTER}),
        "noise": sum(1 for c in clusters if c == NOISE_CLUSTER),
        "noise_rate": round(sum(1 for c in clusters if c == NOISE_CLUSTER) / len(rows), 4),
        "adversarial": sum(1 for row in rows if row[2] == "adversarial"),
        "edge_cases": sum(1 for row in rows if row[3] or row[2] == "adversarial"),
        "judged": sum(1 for row in rows if row[4]),
    }

    if clustered:
        truth = [f for f, _ in clustered]
        found = [c for _, c in clustered]
        metrics["homogeneity"] = round(homogeneity_score(truth, found), 4)
        metrics["completeness"] = round(completeness_score(truth, found), 4)
        metrics["adjusted_rand"] = round(adjusted_rand_score(truth, found), 4)
    else:
        metrics["homogeneity"] = 0.0

    scores = [row[4]["score"] for row in rows if row[4]]
    if scores:
        metrics["mean_quality"] = round(sum(scores) / len(scores), 2)
        metrics["quality_levels"] = len(set(scores))

    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
