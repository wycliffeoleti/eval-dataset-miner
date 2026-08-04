# Phase 5 design — the curation dashboard

*Written 2026-08-04, before implementation. BASWE Project 13, Phase 5 only.*

## The problem

Everything built so far decides automatically. Phase 3 routes what it is unsure about into
a review queue, and nothing yet works that queue. Phase 5 is the human-in-the-loop layer:
where a person overrides the machine, and where that override is recorded well enough to be
audited and measured.

## Architecture

```
review_queue ──► CurationService ──► approve / edit / reject / annotate
                       │                        │
                       │                  eval_cases updated
                       │                  + reviews appended (attributed)
                       ▼
              Agreement + Throughput          Streamlit shell
              (Cohen's κ, per reviewer)       dataset explorer + queue

evalmine.pipeline.nightly ──► ingest → classify → label → dedup, one shot
```

```
evalmine/curation/
├── models.py     Review, ReviewAction, LabelSnapshot, AgreementReport, ThroughputStats
├── service.py    CurationService — every decision, fully tested
├── agreement.py  raw agreement, Cohen's κ, throughput
└── app.py        Streamlit shell, rendering only
evalmine/pipeline/nightly.py
evalmine/store/reviews*.py + migrations/005_reviews.sql
```

## The four design bets

**No unattributed mutation.** Every action records the reviewer, the action, the time, and
what changed — required by the signature, the same rule the flag store in a sibling project
enforces for the same reason. A dataset where nobody can tell who approved what is not
auditable, and auditability is the entire justification for a review queue existing.

**Reviews are append-only; the case is updated.** An edit writes the human's values onto
the case *and* appends a review holding before and after. Queries stay simple, history is
preserved, and agreement stays computable — agreement needs each reviewer's own judgement,
not the merged result, so overwriting would destroy the input the metric runs on.

**Agreement is Cohen's κ, reported next to raw agreement.** Two reviewers who each approve
95% of what they see agree about 90% of the time while agreeing on nothing informative. κ
corrects for chance. Both are reported because the *gap* between them is the interesting
number. `scikit-learn` is already a dependency.

κ is undefined when every annotation is identical — there is no variance to correct
against. That is reported as "undefined" rather than as 1.0, which would be the same false
comfort in a different costume.

**The UI is a shell over a tested service.** All logic in `curation/service.py`; `app.py`
renders. `streamlit.testing.v1.AppTest` then drives the real app headlessly, clicking
buttons and asserting on rendered state, so the one place a reviewer actually touches is not
the one place without tests.

## Reuse rather than new code

* "Similar existing test cases for context" is Phase 3's `find_near_duplicate` at a lower
  threshold — neighbours instead of duplicates.
* Rejected cases need no runner change: `EvalRunner` already evaluates only `accepted`.
* The review queue table already exists from Phase 3; Phase 5 adds the *actions* taken.

## Store changes

`EvalCaseRepository` gains `update(case)` — replaces an existing case, returns `False` if
absent. Deliberately distinct from `add`, which is first-write-wins: curation is the one
place a stored case is *meant* to change, and giving that its own verb keeps the idempotency
guarantee everywhere else intact.

A new `ReviewRepository` follows the established pattern: protocol, in-memory, PostgreSQL,
one shared contract suite. Fifth instance.

## Nightly

`python -m evalmine.pipeline.nightly` runs ingest → classify → label → dedup once and exits.
A `nightly` Compose service invokes it; cron and systemd-timer forms are documented. The
acceptance run executes it directly, so the pipeline is verified deterministically rather
than by waiting overnight to find out it was broken.

## Exit criteria

```bash
uv run pytest tests/phase5 -q       # exits 0, no services
bash scripts/acceptance_phase5.sh   # exits 0, real PostgreSQL + Ollama
```

The acceptance run must prove:

- approve, edit and reject each change the case and leave an attributed record;
- a rejected case leaves the dataset and is no longer evaluated;
- two reviewers on a shared sample produce a real agreement figure, with κ below raw
  agreement;
- throughput is counted per reviewer;
- the nightly one-shot grows the dataset and adds nothing on a second run;
- the dashboard boots headlessly and renders the queue.

## Out of scope

Phase 6's demo recording and portfolio narrative. No paid APIs; Streamlit is OSS and runs
locally.
