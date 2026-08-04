# Project guide matrix

Every requirement in the BASWE Project 13 build guide, and its status here. Phase 1 is
built; Phases 2–6 are not, and are listed so the boundary is explicit rather than implied.

Legend: **Done** — built and covered by a test or an acceptance check.
**Not built** — out of scope for this build.

## Phase 1 — Log ingestion and normalization layer

| # | Requirement | Status | Where |
|---|---|---|---|
| 1 | Log schema captures user prompt, system prompt, model, raw response, latency, token counts | Done | `core/models.py` |
| 1 | …user feedback signals (thumbs up/down, edits, retries) | Done | `FeedbackSignal` — four channels, `is_negative` counts all of them |
| 1 | …the application feature that generated the call, and a timestamp | Done | `feature`, `occurred_at` (tz-aware UTC, naive rejected) |
| 1 | Normalize across all LLM call sites into this unified format | Done | `core/validation.py`; JSONL and OTLP of the same call yield identical `log_id` |
| 2 | Adapter: structured JSON logs | Done | `adapters/jsonl.py` — line and array forms, dotted-path field map |
| 2 | Adapter: OpenTelemetry traces | Done | `adapters/otel.py` — `gen_ai.*` conventions, attributes and span events |
| 2 | Adapter: direct database reads | Done | `adapters/sqlsource.py` — DB-API 2.0, batched, connection-safe |
| 2 | Pipeline deduplicates | Done | `core/fingerprint.py` + `ON CONFLICT DO NOTHING`; re-ingest of 5000 stores 0 |
| 2 | Pipeline validates schema compliance | Done | `core/validation.py` — rejection value, never an exception |
| 2 | Pipeline writes to the central log store | Done | `store/postgres.py`, `migrations/001_logs.sql` |
| 2 | Configurable redaction rules (regex patterns) | Done | `redaction/rules.py` — 11 defaults, TOML override |
| 2 | …named entity detection | **Partial** | `Detector` protocol is the seam and is covered by a test; no NER model ships. See note below |
| 2 | …cleans sensitive data *before* storage | Done | Enforced twice: repository refuses `redaction IS NULL`, and so does the SQL schema |
| 3 | Sampling: uniform random | Done | `core/sampling.py` |
| 3 | Sampling: stratified by feature / model / error-status | Done | Largest-remainder allocation, per-stratum floor |
| 3 | Sampling: signal-boosted on negative feedback, retries, high latency | Done | Efraimidis–Spirakis weighting; 3.2× uniform's trouble yield |
| 3 | Sampling configurable per pipeline run | Done | `SamplingPlan`; `--mode/--size/--seed/--strata/--latency-percentile` |

### The one partial

The guide asks for "regex patterns, named entity detection". Regex is complete. NER is
present as an interface, not an implementation: `Detector` is a protocol, `RegexDetector`
implements it, and a test drives a custom detector through the engine end to end to prove
a spaCy or Presidio detector drops in without the engine changing.

Shipping an NER model was deliberately deferred rather than forgotten. It adds spaCy and
a model download to a layer that currently has zero runtime dependencies, and the
structured identifiers regex catches — addresses, cards, keys, tokens — are what actually
leaks into prompts. Names and places are the next increment, not this one.

## Phases 2–6 — not built

| Phase | Requirement | Status |
|---|---|---|
| 2 | Embed prompts, cluster with HDBSCAN, name clusters, track sizes | Not built |
| 2 | Identify edge cases: poor-clustering prompts, low confidence, rephrase retries, unusual lengths, filtered responses | Not built |
| 2 | LLM-as-judge quality score 1–5; positive and negative test cases | Not built |
| 2 | Difficulty estimator: simple / moderate / hard / adversarial | Not built |
| 3 | Golden answers with chain-of-thought; rubrics for subjective questions | Not built |
| 3 | Multi-dimensional labels: expected quality, expected behaviour, required and forbidden assertions | Not built |
| 3 | Confidence-based routing to a human review queue | Not built |
| 3 | Near-duplicate dedup against existing eval cases (cosine > 0.92); coverage metrics | Not built |
| 4 | Eval harness against any model endpoint; per-category / per-difficulty report | Not built |
| 4 | Regression detection against the previous run | Not built |
| 4 | Dataset growth, coverage heatmap, freshness | **Groundwork only** — `first_seen_at` and `CorpusStats` exist and are tested; no dashboard |
| 5 | Curation dashboard, review queue, inter-annotator agreement | Not built |
| 5 | Containerize and schedule nightly | **Partial** — `compose.yaml` runs the pipeline; no scheduler |
| 6 | Demo recording, portfolio narrative | Not built |

## Deviations from the guide

**PostgreSQL over ClickHouse.** The guide offers either. PostgreSQL was chosen for JSONB,
partial indexes, and `ON CONFLICT DO NOTHING` — and because the repository sits behind a
protocol with two implementations already, so a ClickHouse store is a third
implementation of a tested contract rather than a rewrite.

**No LLM in Phase 1.** The guide's tech-stack table lists GPT-4o or Claude Sonnet for
"labelling and quality assessment". That is Phase 2 and 3 work; Phase 1 needs no model.
When it is needed, the judge will run against a local Ollama, not a paid API.

**Traffic is generated.** There is no production system behind this project. The
generator is seeded and deterministic, and every record carries `synthetic: true` in a
column with no default.
