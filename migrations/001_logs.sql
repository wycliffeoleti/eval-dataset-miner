-- The central log store.
--
-- The constraints here restate the schema's in-memory invariants at the database
-- level. That redundancy is deliberate: this table is the thing that outlives
-- the process, and the guarantees that matter most -- no unredacted text, no
-- unlabelled provenance -- should not depend on every future writer going
-- through the Python layer.

CREATE TABLE IF NOT EXISTS interaction_logs (
    log_id            TEXT PRIMARY KEY,

    occurred_at       TIMESTAMPTZ NOT NULL,
    -- The store's own clock, not the log's. Corpus freshness -- what share of
    -- the dataset arrived recently -- is measured from this, independently of
    -- when the underlying traffic happened.
    first_seen_at     TIMESTAMPTZ NOT NULL,

    feature           TEXT NOT NULL CHECK (feature <> ''),
    model             TEXT NOT NULL CHECK (model <> ''),
    provider          TEXT NOT NULL CHECK (provider <> ''),
    environment       TEXT NOT NULL DEFAULT 'production',
    session_id        TEXT,
    source            TEXT NOT NULL DEFAULT '',

    -- No default. Every row must state whether its traffic was simulated.
    synthetic         BOOLEAN NOT NULL,

    status            TEXT NOT NULL
                      CHECK (status IN ('ok', 'error', 'content_filtered', 'timeout')),
    finish_reason     TEXT,

    latency_ms        INTEGER NOT NULL CHECK (latency_ms >= 0),
    prompt_tokens     INTEGER NOT NULL CHECK (prompt_tokens >= 0),
    completion_tokens INTEGER NOT NULL CHECK (completion_tokens >= 0),

    system_prompt     TEXT NOT NULL DEFAULT '',
    user_prompt       TEXT NOT NULL CHECK (user_prompt <> ''),
    response_text     TEXT NOT NULL DEFAULT '',

    params            JSONB NOT NULL DEFAULT '{}'::jsonb,
    feedback          JSONB NOT NULL DEFAULT '{}'::jsonb,

    -- NOT NULL is the database-level half of "nothing unredacted reaches the
    -- store". A writer that bypasses the repository still cannot insert a row
    -- that has not been through a redaction policy.
    redaction         JSONB NOT NULL,

    -- A failed call legitimately has no response text; a successful one with
    -- none is a broken record.
    CONSTRAINT response_present_when_ok
        CHECK (status <> 'ok' OR response_text <> '')
);

-- Sampling and the corpus stats read by segment and by time window; these are
-- the two axes every Phase 1 query moves along.
CREATE INDEX IF NOT EXISTS interaction_logs_feature_time
    ON interaction_logs (feature, occurred_at);
CREATE INDEX IF NOT EXISTS interaction_logs_model
    ON interaction_logs (model);
CREATE INDEX IF NOT EXISTS interaction_logs_status
    ON interaction_logs (status);
-- Partial: failures are a small share of traffic and the whole point of
-- signal-boosted sampling, so the index that finds them should be small too.
CREATE INDEX IF NOT EXISTS interaction_logs_failures
    ON interaction_logs (occurred_at)
    WHERE status <> 'ok';
