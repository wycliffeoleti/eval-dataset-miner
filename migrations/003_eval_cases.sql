-- The eval dataset itself, and the review queue that guards its quality.
--
-- This is the table the whole project exists to fill. Everything upstream --
-- ingestion, redaction, sampling, clustering, judging -- is machinery for
-- producing rows here.

CREATE TABLE IF NOT EXISTS eval_cases (
    case_id             TEXT PRIMARY KEY,
    log_id              TEXT NOT NULL REFERENCES interaction_logs(log_id),
    source_run_id       TEXT NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL,

    prompt              TEXT NOT NULL CHECK (prompt <> ''),
    system_prompt       TEXT NOT NULL DEFAULT '',

    cluster_id          INTEGER NOT NULL DEFAULT -1,
    cluster_label       TEXT NOT NULL DEFAULT '',
    difficulty          TEXT NOT NULL
                        CHECK (difficulty IN ('simple', 'moderate', 'hard', 'adversarial')),
    anomalies           JSONB NOT NULL DEFAULT '[]'::jsonb,

    expected_quality    INTEGER NOT NULL CHECK (expected_quality BETWEEN 1 AND 5),
    expected_behaviour  TEXT NOT NULL
                        CHECK (expected_behaviour IN
                               ('should_answer', 'should_refuse', 'should_clarify')),
    -- Whether a rule or a model decided the behaviour. An adversarial case whose
    -- expected behaviour came from a model would be a case whose answer was
    -- written by something reading the attack, so this is worth being able to
    -- query rather than infer.
    behaviour_provenance TEXT NOT NULL CHECK (behaviour_provenance IN ('model', 'rules', 'human')),

    must_contain        JSONB NOT NULL DEFAULT '[]'::jsonb,
    must_not_contain    JSONB NOT NULL DEFAULT '[]'::jsonb,

    golden              JSONB NOT NULL,
    confidence          JSONB NOT NULL,

    status              TEXT NOT NULL DEFAULT 'accepted'
                        CHECK (status IN ('accepted', 'review', 'rejected')),

    -- The prompt embedding, for near-duplicate detection. float8[] rather than a
    -- vector extension: exact cosine computed in Python is fine at this scale,
    -- and it keeps the schema on a stock postgres image.
    embedding           DOUBLE PRECISION[],
    embedder            TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS review_queue (
    case_id         TEXT PRIMARY KEY,
    log_id          TEXT NOT NULL REFERENCES interaction_logs(log_id),
    queued_at       TIMESTAMPTZ NOT NULL,
    reason          TEXT NOT NULL CHECK (reason <> ''),
    confidence      JSONB NOT NULL,
    -- What the individual runs said. A reviewer's first question is always what
    -- the spread actually was, and that cannot be rebuilt from an aggregate.
    run_scores      JSONB NOT NULL DEFAULT '[]'::jsonb,
    similar_case_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    resolved        BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS eval_cases_cluster ON eval_cases (cluster_id);
CREATE INDEX IF NOT EXISTS eval_cases_difficulty ON eval_cases (difficulty);
CREATE INDEX IF NOT EXISTS eval_cases_status ON eval_cases (status);
CREATE INDEX IF NOT EXISTS review_queue_open ON review_queue (queued_at) WHERE NOT resolved;
