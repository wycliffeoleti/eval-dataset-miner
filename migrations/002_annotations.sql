-- Classification output: runs, the clusters they discovered, the annotations
-- they produced, and a cache of judgements that outlives any single run.
--
-- Annotations are scoped to a run because cluster ids are only meaningful within
-- the run that assigned them. Re-clustering with a different min_cluster_size
-- renumbers everything; without run scoping, a second run would silently
-- corrupt the meaning of every id stored by the first.

CREATE TABLE IF NOT EXISTS classification_runs (
    run_id           TEXT PRIMARY KEY,
    created_at       TIMESTAMPTZ NOT NULL,

    -- Everything that changes the output is part of the run's identity. A run
    -- whose embedder is unrecorded cannot be compared with any other run, which
    -- makes its annotations un-poolable.
    embedder         TEXT NOT NULL CHECK (embedder <> ''),
    judge            TEXT NOT NULL CHECK (judge <> ''),
    prompt_version   TEXT NOT NULL CHECK (prompt_version <> ''),
    min_cluster_size INTEGER NOT NULL CHECK (min_cluster_size >= 2),
    sample_size      INTEGER NOT NULL CHECK (sample_size >= 0),
    seed             INTEGER NOT NULL,
    sampling_mode    TEXT NOT NULL DEFAULT 'signal_boosted'
);

CREATE TABLE IF NOT EXISTS clusters (
    run_id          TEXT NOT NULL REFERENCES classification_runs(run_id) ON DELETE CASCADE,
    cluster_id      INTEGER NOT NULL,
    label           TEXT NOT NULL CHECK (label <> ''),
    size            INTEGER NOT NULL CHECK (size >= 0),
    terms           JSONB NOT NULL DEFAULT '[]'::jsonb,
    representatives JSONB NOT NULL DEFAULT '[]'::jsonb,
    PRIMARY KEY (run_id, cluster_id)
);

CREATE TABLE IF NOT EXISTS annotations (
    run_id              TEXT NOT NULL REFERENCES classification_runs(run_id) ON DELETE CASCADE,
    log_id              TEXT NOT NULL REFERENCES interaction_logs(log_id),

    cluster_id          INTEGER NOT NULL,
    cluster_probability DOUBLE PRECISION NOT NULL
                        CHECK (cluster_probability BETWEEN 0 AND 1),

    difficulty          TEXT NOT NULL
                        CHECK (difficulty IN ('simple', 'moderate', 'hard', 'adversarial')),
    difficulty_source   TEXT NOT NULL CHECK (difficulty_source IN ('features', 'judge')),
    anomalies           JSONB NOT NULL DEFAULT '[]'::jsonb,

    -- Nullable on purpose. "Not judged" and "judged as mediocre" are different
    -- facts, and a review queue that cannot tell them apart has nothing to work
    -- from.
    quality             JSONB,

    PRIMARY KEY (run_id, log_id)
);

-- A judgement outlives the run that produced it: the same interaction under the
-- same judge and the same prompt has the same verdict, so a re-run should cost
-- no inference. All three columns are the key for exactly that reason.
CREATE TABLE IF NOT EXISTS judgements (
    log_id         TEXT NOT NULL REFERENCES interaction_logs(log_id),
    judge_id       TEXT NOT NULL CHECK (judge_id <> ''),
    prompt_version TEXT NOT NULL CHECK (prompt_version <> ''),
    verdict        JSONB NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (log_id, judge_id, prompt_version)
);

CREATE INDEX IF NOT EXISTS annotations_run_cluster ON annotations (run_id, cluster_id);
CREATE INDEX IF NOT EXISTS annotations_difficulty ON annotations (run_id, difficulty);
-- Partial: edge cases are a small slice of any run and the whole point of the
-- phase, so the index that finds them should be small too.
CREATE INDEX IF NOT EXISTS annotations_edge_cases ON annotations (run_id)
    WHERE jsonb_array_length(anomalies) > 0 OR difficulty = 'adversarial';
