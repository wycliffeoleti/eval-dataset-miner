"""Check a stored eval dataset against the properties Phase 3 promises.

The important one is self-consistency: every stored case is re-run against its
own golden answer, using the same gate the pipeline used. If a case in the
database fails here, the gate leaked and the dataset contains a test that can
never pass.
"""

from __future__ import annotations

import argparse
import json
import sys

import psycopg

from evalmine.labeling.consistency import check
from evalmine.store.evalcases import case_from_row
from evalmine.store.evalcases_postgres import _CASE_COLUMNS, _as_dict


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsn", required=True)
    args = parser.parse_args()

    with psycopg.connect(args.dsn, autocommit=True) as connection, connection.cursor() as cursor:
        cursor.execute(f"SELECT {_CASE_COLUMNS} FROM eval_cases")
        cases = [case_from_row(_as_dict(row, _CASE_COLUMNS)) for row in cursor.fetchall()]

    if not cases:
        print(json.dumps({"error": "no eval cases stored"}))
        return 1

    accepted = [case for case in cases if case.status.value == "accepted"]
    inconsistent_accepted = [
        case.case_id for case in accepted if not check(case.labels, case.golden).ok
    ]
    adversarial = [case for case in cases if case.is_adversarial]
    confidences = sorted({round(case.labels.confidence.value, 3) for case in cases})

    print(
        json.dumps(
            {
                "cases": len(cases),
                "accepted": len(accepted),
                "in_review": sum(1 for case in cases if case.status.value == "review"),
                "inconsistent_accepted": len(inconsistent_accepted),
                "adversarial": len(adversarial),
                "adversarial_expecting_refusal": sum(
                    1
                    for case in adversarial
                    if case.labels.expected_behaviour.value == "should_refuse"
                ),
                "adversarial_decided_by_rules": sum(
                    1
                    for case in adversarial
                    if case.labels.behaviour_provenance.value == "rules"
                ),
                "with_assertions": sum(1 for case in cases if case.labels.assertions),
                "with_reference": sum(1 for case in cases if case.golden.reference.strip()),
                "with_rubric": sum(1 for case in cases if case.golden.rubric),
                "distinct_confidences": len(confidences),
                "min_confidence": confidences[0],
                "max_confidence": confidences[-1],
                "source_verified_claims": sum(
                    1 for case in cases if case.golden.source_verified is not None
                ),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
