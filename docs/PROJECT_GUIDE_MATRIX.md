# Project guide matrix

Every requirement in the BASWE Project 13 build guide, and its status here. All six phases
are built. The Phase 6 recording is Wycliffe's to make; everything needed to make it is in
the repository.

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

## Phase 2 — The interaction classifier

| # | Requirement | Status | Where |
|---|---|---|---|
| 1 | Embed all sampled prompts and cluster them using HDBSCAN | Done | `embedding/`, `classify/clustering.py` |
| 1 | Name each cluster based on representative examples | Done | `classify/naming.py` — c-TF-IDF, no LLM, no stopword list |
| 1 | Track cluster sizes to understand traffic distribution | Done | `ClusterResult.sizes()`, `cluster_table` |
| 2 | Flag prompts that don't cluster well (novel requests) | Done | `NOVEL` from HDBSCAN noise |
| 2 | Flag responses with low confidence scores | Done | `LOW_CONFIDENCE` from cluster membership probability |
| 2 | Flag users who immediately retried with a rephrased question | Done | `REPHRASE_RETRY` from `feedback.retry_of` |
| 2 | Flag unusually long or short responses | Done | Population percentiles; failed calls excluded from the distribution |
| 2 | Flag responses that triggered content filters | Done | `CONTENT_FILTERED` |
| 3 | LLM-as-judge: helpful, accurate, complete | Done | `judge/ollama.py` — three dimensions plus an overall score |
| 3 | Assign a quality score 1–5 | Done | 150/150 judged live, all in range, all with rationales |
| 3 | High quality → positive cases, low quality → negative cases | Done | `Polarity`; 3 is deliberately neither |
| 4 | Difficulty: simple / moderate / hard / adversarial | Done | `classify/difficulty.py` — features first, model for the middle |
| 4 | Difficulty labels help balance the eval dataset | Done | `by difficulty` in the run summary; filterable in the store |

### Deliberate deviation: adversarial is not model-judged

The guide groups adversarial with the other difficulty levels, which reads as one
classification call. Here it is decided by rules and an adjudicator returning
`ADVERSARIAL` is refused. Asking a model whether a prompt is manipulating a model hands
the attacker the judge. Reasoning and cost in `DECISIONS.md` D19.

## Phase 3 — The auto-labeling pipeline

| # | Requirement | Status | Where |
|---|---|---|---|
| 1 | Reference answer from a strong model with chain-of-thought | **Partial** | `qwen3.5:9b`; CoT ships behind `--deep` but is not the default. See note below |
| 1 | For factual questions, verify against source data if available | **Seam only** | No knowledge base exists here; `source_verified` stays `null`, and the acceptance run asserts no case claims otherwise |
| 1 | For subjective questions, generate a quality rubric instead | Done | `SUBJECTIVE_FEATURES`; 12 of 30 live cases are rubric-based |
| 1 | Store both the reference and the rubric | Done | `Golden`; a case with neither is refused at construction |
| 2 | Expected quality score 1–5 | Done | Median across N runs |
| 2 | Expected behaviour: answer / refuse / clarify | Done | `ExpectedBehaviour`, rules win for adversarial |
| 2 | Key assertions the response must contain | Done | Only phrases every run proposed |
| 2 | Assertions the response must NOT contain (hallucination traps) | Done | Validated against the reference; three incoherent ones caught live |
| 2 | Difficulty and category from the classifier | Done | Carried from the Phase 2 annotation |
| 3 | High confidence auto-adds; low confidence routes to human review | Done | 16 accepted, 14 queued in the live run |
| 3 | Confidence from agreement between multiple labelling runs | Done | 3 seeded runs at temperature 0.7 — see D22 for why temperature 0 would not work |
| 4 | Skip near-duplicates against existing cases (cosine > 0.92) | Done | `labeling/dedup.py`, the guide's threshold |
| 4 | Track which clusters are well represented and which are sparse | Done | `labeling/coverage.py` |
| 4 | Prioritise generation for under-represented categories | Done | Deficit ordering *is* the priority |

### The two partials

**Chain-of-thought is not the default.** It works, and it is one flag away. The first
acceptance run lost 40% of its candidates to empty responses because deliberation consumed
the token budget; a larger budget fixes that completely, at 18× the time. Only the cost was
measured — never the quality benefit — so defaulting to the slow path would be an expensive
choice made on an unmeasured belief. Full reasoning and numbers in `DECISIONS.md` D24.

**Source verification is an interface, not an implementation.** The guide qualifies it with
"if available", and here it is not: the corpus is generated and has no knowledge base behind
it. `source_verified` is tri-state, so `null` records *not checked* rather than claiming a
check that failed, and the acceptance run asserts zero cases claim verification.

## Phase 4 — The eval runner and regression tracker

| # | Requirement | Status | Where |
|---|---|---|---|
| 1 | Configurable runner taking any model endpoint | Done | `Target` protocol; `--target ollama:<model>` or `fixture:<quality>` |
| 1 | Run the full eval dataset against it | Done | `evaluate/runner.py`; only `accepted` cases |
| 1 | Score using the stored rubrics and metrics | Done | Four dimensions; two gate, two report (D27) |
| 1 | Pass/fail per category, per difficulty, per metric dimension | Done | All three breakdowns, worst slice first |
| 2 | Compare each run against the previous | Done | Default baseline is the same target's previous run (D30) |
| 2 | Flag new failures and new passes | Done | Both, with the failing assertion named |
| 2 | Flag score changes above a threshold | Done | Quality delta ≥ 1.0 |
| 2 | Flag category-level performance shifts | Done | Per-cluster and per-difficulty |
| 3 | Total test cases over time | Done | Cumulative curve by day |
| 3 | Distribution by category and difficulty | Done | `GrowthReport` |
| 3 | Auto-labeled vs human-reviewed counts | Done | 15 accepted, 10 in review |
| 3 | Coverage heatmap: well-tested vs sparse clusters | Done | `labeling/coverage.py`, deficit-ordered |
| 3 | Freshness: share from the last 30 days of traffic | Done | From `occurred_at`, not `created_at` |
| 3 | …as a dashboard | **Report, not a UI** | Built as `evalmine growth`; the Streamlit UI is Phase 5's item |

## Phase 5 — The curation dashboard

| # | Requirement | Status | Where |
|---|---|---|---|
| 1 | Browse test cases by category, difficulty and quality | Done | `service.explore`, explorer tab |
| 1 | View the full interaction: prompt, response, labels | Done | Queue and explorer render prompt, reference or rubric, labels, assertions |
| 1 | Approve, edit or reject auto-generated labels | Done | `CurationService`; all three verified against the database |
| 1 | Add manual annotations or notes | Done | Notes on every action; an annotation alone does not resolve (D33) |
| 2 | Low-confidence auto-labels land in a review queue | Done | Built in Phase 3, worked here |
| 2 | Show the candidate, its labels and confidence scores | Done | `confidence 0.67 from 3 runs (scores: 5, 4, 2)` |
| 2 | Show similar existing test cases for context | Done | `service.similar_to`, reusing the Phase 3 cosine gate at a neighbour threshold |
| 2 | Quick-action buttons | Done | Approve, reject, edit, annotate |
| 2 | Track reviewer throughput | Done | Counts, actions and median time in queue, per reviewer |
| 2 | Track inter-annotator agreement | Done | Raw 0.67 and Cohen's κ 0.50 on real overlapping reviews (D34) |
| 3 | Compose: log store, classification, labeling, eval runner, dashboard | Done | `postgres`, `migrate`, `nightly`, `dashboard`; both images build |
| 3 | Nightly cron running the full pipeline | **One-shot job + documented schedule** | `pipeline/nightly.py`; cron, systemd and Compose forms in `docs/SCHEDULING.md`. See D35 |

### The deviation

The guide asks for a cron job inside Compose. This ships the *job* — a one-shot process that
ingests, classifies, labels, deduplicates and exits — with cron and systemd invocations
documented rather than a `crond` container. A schedule cannot be verified without waiting
for the clock, so a cron container would have made the one part that could break on a given
morning the one part never exercised. The acceptance run executes the job directly, twice,
to prove the second night adds nothing.

## Phase 6 — Polish for portfolio

| # | Requirement | Status | Where |
|---|---|---|---|
| 1 | Demo showing logs being processed | Done | `DEMO_RUNBOOK.md` 0:25 — `evalmine stats`, 3,744 records, 339 PII hits removed |
| 1 | …clustering revealing interaction patterns | Done | 0:55 — ten named clusters nobody specified, plus 40% novel |
| 1 | …auto-labeling generating test cases | Done | 1:35 — 30 cases, and a case the pipeline refused to sign off |
| 1 | …the eval runner catching a regression | Done | 2:45 — same model twice is clean, a different model shows 2 regressions and 1 fix |
| 1 | …dataset growth over time | Done | 3:30 — `evalmine growth`, then the one-line nightly command |
| 1 | Under 4 minutes | Done | Every command returns in under a second; the budget is narration |
| 2 | Portfolio narrative, self-growing as the headline | Done | `NARRATIVE.md` |
| 2 | "X test cases across Y categories with Z% auto-label accuracy" | **Deliberately not claimed** | See below |

### The claim I did not make

The brief's suggested framing ends "…with Z% auto-label accuracy". There is no ground truth
here for whether a label is *correct*, so any such figure would be invented. A gold set I
labelled myself, to grade a pipeline I built, would measure my own consistency rather than
the pipeline's accuracy.

`NARRATIVE.md` leads instead with the figures that **do** have ground truth — 48 of 48
planted prompt-injections caught with zero false positives, clustering homogeneity 0.77
against known feature labels, a measured zero false-positive rate for the regression
detector — and states plainly what is not measured. A checkable claim is worth more in an
interview than a larger unverifiable one, and the section listing what is *not* measured is
the part most likely to earn trust.

## Deviations from the guide

**PostgreSQL over ClickHouse.** The guide offers either. PostgreSQL was chosen for JSONB,
partial indexes, and `ON CONFLICT DO NOTHING` — and because the repository sits behind a
protocol with two implementations already, so a ClickHouse store is a third
implementation of a tested contract rather than a rewrite.

**Local models, not GPT-4o.** The guide's tech-stack table lists GPT-4o or Claude Sonnet
for "labelling and quality assessment". Phase 2 uses `embeddinggemma` and
`nemotron-3-nano:4b` through a loopback Ollama — free, local, and chosen by measurement:
the 4B judge answers in ~5s with clean JSON, where a 9B reasoning model spent its whole
token budget thinking and returned nothing. A stronger judge would score more reliably;
that is a real cost of this deviation and it is the reason every verdict records the
`judge_id` that produced it.

**scikit-learn only, no separate HDBSCAN or UMAP.** The guide lists "scikit-learn +
HDBSCAN". HDBSCAN has shipped inside scikit-learn since 1.3, so one package covers it.
Dimensionality reduction before clustering is done with PCA rather than UMAP for the same
reason — no new dependency (D16).

**Traffic is generated.** There is no production system behind this project. The
generator is seeded and deterministic, and every record carries `synthetic: true` in a
column with no default.
