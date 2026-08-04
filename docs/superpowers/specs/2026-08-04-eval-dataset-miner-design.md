# eval-dataset-miner — Phase 1 design

*Written 2026-08-04, before implementation. BASWE Project 13, Phase 1 only.*

## The problem

The hard part of LLM evaluation is not the harness, it is the dataset. Hand-curated
golden sets go stale as soon as traffic shifts, and the interactions worth testing are
precisely the ones nobody thinks to write down: the ambiguous prompt, the question the
user rephrased three times, the response that tripped a content filter. Production logs
already contain them.

Phase 1 builds the layer everything else reads from: a unified log schema, source
adapters, PII redaction, deduplication, a queryable store, and sampling. If the schema is
wrong or PII leaks into the store, every later phase inherits the defect — which is why
this phase gets its own spec rather than being treated as plumbing.

## Constraints

No paid APIs; anything installed must be free and local. Phase 1 needs no model at all.
There is no production system, so the corpus is generated — and must say so in a way that
cannot be forgotten.

## Architecture

One direction of flow, each stage independently testable:

```
LogSource            validate        redact          fingerprint       LogRepository
  jsonl / otel / sql  →  coerce   →   before      →   content hash  →   memory | postgres
                         or reject    storage         dedup
                                                             ↓
                                       SamplingPlan → uniform | stratified | signal_boosted
```

**Adapters know file formats; validation knows the schema.** An adapter's job ends once
it has produced a flat mapping in canonical field names. Every type coercion, default,
and compliance check lives in `core/validation.py` — one place, so three adapters cannot
drift into three notions of a valid record.

**Nothing raises on bad input.** A corrupt line, an unreadable file, and a dead database
connection are all expected in a nightly run over other people's logs. Each becomes a
counted rejection carrying a source pointer and a reason — never the record itself, since
rejections land in reports and dashboards.

## The two invariants

Both enforced by the type rather than by convention, because both erode quietly once
there is a deadline.

1. **Nothing unredacted reaches the store.** `redaction` is tri-state: `None` until the
   redactor has run, and a clean report is a distinct value from no report. The repository
   refuses `None`; the migration restates it as `NOT NULL`.
2. **Every record declares its provenance.** `synthetic` has no default, so the claim
   "simulated production traffic" is checkable against the column.

Plus: timestamps are tz-aware UTC, rejected if naive. Mixed-timezone timestamps do not
fail loudly — they silently skew every later time-window query.

## Component decisions

**Identity** — SHA-256 over `(feature, model, system_prompt, user_prompt, response_text)`,
length-prefixed so content cannot shift across a field boundary and collide. Timestamp,
latency, and source path are excluded: all change on re-export, and including any of them
would duplicate the corpus nightly. Taken *before* redaction, because two prompts
differing only in PII redact to identical text and would otherwise collide.

**Redaction** — a configurable rule set, not a hardcoded list; what counts as sensitive is
a deployment decision. Regex plus a Luhn check on cards, because a redactor that mangles
ordinary text destroys the corpus it protects. Idempotence is structural: existing
placeholders are protected regions. A `Detector` protocol is the seam for NER later.

**Store** — a protocol with an in-memory and a PostgreSQL implementation sharing one
contract suite. The in-memory store round-trips through the same serialisation helpers
rather than holding objects, so an encoding bug fails with no database running.

**Sampling** — three modes behind one `SamplingPlan`. Draws are keyed on a hash of the
record's own id and the run seed rather than drawn from a stream, making every mode
order-independent and reproducible from the seed alone. Stratified allocation uses
largest-remainder with a per-stratum floor, or rare segments round away to zero.
Signal-boosted uses Efraimidis–Spirakis weighting with a non-zero base weight — an eval
set of only failures can detect a fix but never a regression. The latency threshold is a
population percentile, not a constant.

## Testing strategy

TDD throughout: failing test first, smallest change that passes, refactor green. Frozen
fingerprint vectors so a refactor cannot quietly re-key the store. The store contract is
parametrized over both implementations. The generator emits the same logs in two
structurally unrelated encodings so an acceptance run can assert they normalize to
identical identities — the strongest available check that the unified schema is real.

## Exit criteria

`uv run pytest tests/phase1 -q` and `bash scripts/acceptance_phase1.sh` both exit 0. The
acceptance run must *prove* rather than assert: re-ingest yields zero new rows; a SQL
query finds no PII in a database whose source files demonstrably contain plenty;
signal-boosted sampling beats uniform decisively on the same corpus.

## Out of scope

Phases 2–6. No clustering, no LLM-as-judge, no eval runner, no dashboard, no scheduler.
