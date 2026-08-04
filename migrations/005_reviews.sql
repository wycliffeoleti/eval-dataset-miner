-- Human review actions.
--
-- Append-only by design. An edit updates the case *and* lands a row here with
-- what it changed, because agreement between two reviewers is computed from each
-- one's own judgement -- overwriting would destroy the input the metric runs on.

CREATE TABLE IF NOT EXISTS reviews (
    review_id       TEXT PRIMARY KEY,
    case_id         TEXT NOT NULL REFERENCES eval_cases(case_id),

    -- No default and a non-empty check. A dataset where nobody can tell who
    -- approved what is not auditable, and auditability is the whole reason a
    -- review queue exists.
    reviewer        TEXT NOT NULL CHECK (reviewer <> ''),
    action          TEXT NOT NULL
                    CHECK (action IN ('approve', 'edit', 'reject', 'annotate')),
    reviewed_at     TIMESTAMPTZ NOT NULL,
    note            TEXT NOT NULL DEFAULT '',

    -- What the labels were before and after. Null for actions that changed
    -- nothing; an edit must carry both.
    label_before    JSONB,
    label_after     JSONB,

    CONSTRAINT edit_records_its_change
        CHECK (action <> 'edit' OR (label_before IS NOT NULL AND label_after IS NOT NULL)),
    CONSTRAINT annotation_has_a_note
        CHECK (action <> 'annotate' OR note <> '')
);

CREATE INDEX IF NOT EXISTS reviews_case ON reviews (case_id);
CREATE INDEX IF NOT EXISTS reviews_reviewer ON reviews (reviewer, reviewed_at);
