-- Eval runs and their per-case results, plus the one column growth tracking needs.
--
-- A run is versioned for the same reason a classification run is: results are
-- only comparable to results produced under the same scorer and target, and a
-- regression report that silently compared across those would report every
-- difference as degradation.

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id          TEXT PRIMARY KEY,
    created_at      TIMESTAMPTZ NOT NULL,
    -- No default and a non-empty check: a run whose target is unknown cannot be
    -- compared with any other run, which is the only thing an eval run is for.
    target          TEXT NOT NULL CHECK (target <> ''),
    judge           TEXT NOT NULL DEFAULT '',
    dataset_size    INTEGER NOT NULL CHECK (dataset_size >= 0),
    scorer_version  TEXT NOT NULL DEFAULT 'score/1'
);

CREATE TABLE IF NOT EXISTS eval_results (
    run_id          TEXT NOT NULL REFERENCES eval_runs(run_id) ON DELETE CASCADE,
    case_id         TEXT NOT NULL REFERENCES eval_cases(case_id),

    verdict         TEXT NOT NULL CHECK (verdict IN ('pass', 'fail', 'indeterminate')),
    response        TEXT NOT NULL DEFAULT '',
    latency_ms      INTEGER NOT NULL CHECK (latency_ms >= 0),

    -- Per-dimension outcomes, so a report can break down by metric dimension and
    -- a failure can name which assertion broke rather than only that one did.
    dimensions      JSONB NOT NULL DEFAULT '[]'::jsonb,
    failure_detail  TEXT NOT NULL DEFAULT '',

    -- Denormalised from the case so a per-category report needs no join, and so
    -- a result stays interpretable if the case is later re-labelled.
    difficulty      TEXT NOT NULL
                    CHECK (difficulty IN ('simple', 'moderate', 'hard', 'adversarial')),
    cluster_id      INTEGER NOT NULL DEFAULT -1,

    PRIMARY KEY (run_id, case_id)
);

-- Freshness -- "what share of the dataset came from the last 30 days of
-- traffic" -- deliberately has no column here. It is answered by joining
-- eval_cases to interaction_logs on occurred_at, which a foreign key already
-- guarantees exists. Denormalising it would add a column nothing writes, and
-- created_at is not a substitute: it records when the case was *labelled*, so
-- re-labelling an old interaction would make it look fresh.

CREATE INDEX IF NOT EXISTS eval_results_verdict ON eval_results (run_id, verdict);
CREATE INDEX IF NOT EXISTS eval_results_difficulty ON eval_results (run_id, difficulty);
CREATE INDEX IF NOT EXISTS eval_runs_target ON eval_runs (target, created_at DESC);
