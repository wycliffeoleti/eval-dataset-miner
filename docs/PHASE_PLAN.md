# Phase Plan

Implements BASWE Project 13 in order. Each phase ends with RED/GREEN test evidence, a
`PHASE_N_EVIDENCE.md`, a clean tree, and a commit on its own branch. A phase is done
when its exit criterion — a command with an exit code — passes, not when it looks done.

## Status

| Phase | Scope | Exit criterion | Status |
|---|---|---|---|
| 1 | Log schema, source adapters, PII redaction, dedup, log store, sampling strategies | `uv run pytest tests/phase1 -q` **and** `scripts/acceptance_phase1.sh` | **Done** — [evidence](PHASE_1_EVIDENCE.md) |
| 2 | Embedding + HDBSCAN clustering, outlier detection, LLM-as-judge quality scoring, difficulty estimator | `uv run pytest tests/phase2 -q` **and** `scripts/acceptance_phase2.sh` | **Done** — [evidence](PHASE_2_EVIDENCE.md) |
| 3 | Golden answers, multi-dimensional labels, confidence routing, near-duplicate dedup against existing eval cases | `uv run pytest tests/phase3 -q` **and** `scripts/acceptance_phase3.sh` | **Done** — [evidence](PHASE_3_EVIDENCE.md) |
| 4 | Eval harness, regression detection, dataset growth tracking | `uv run pytest tests/phase4 -q` **and** `scripts/acceptance_phase4.sh` | **Done** — [evidence](PHASE_4_EVIDENCE.md) |
| 5 | Curation dashboard, review queue, nightly schedule | `uv run pytest tests/phase5 -q` **and** `scripts/acceptance_phase5.sh` | **Done** — [evidence](PHASE_5_EVIDENCE.md) |
| 6 | Demo runbook, portfolio narrative | timed runbook under 4 minutes; every claim traced to a script | **Done** — recording is Wycliffe's |

All six phases are built. The Phase 6 recording itself is Wycliffe's to make; the runbook, the
setup script and the narrative are here.

## What exists now

**956 tests with no services running; 1048 with PostgreSQL and Ollama reachable.** The
difference is the three store contracts run against a real database and the embedder,
judge, labeller and clustering tests run against real local models — the same test bodies,
not a weaker set.

Phase 1 is standard library only. Phases 2 through 4 add numpy and scikit-learn, and
nothing else: HDBSCAN ships inside scikit-learn, and Ollama is reached over stdlib urllib.
Phase 5 adds Streamlit as an optional extra — everything but the dashboard works without it,
and the service the dashboard renders is tested independently.

| Module | Tests |
|---|---|
| `core/models.py` + `clock.py` | 34 — tz normalisation, the synthetic and redaction invariants, failed-call handling |
| `core/fingerprint.py` | 20 — canonicalisation, field-boundary forgery, frozen vectors |
| `core/validation.py` | 31 — six timestamp encodings, coercion, every rejection path |
| `redaction/` | 43 — each rule, Luhn, idempotence, overlap resolution, policy loading |
| `adapters/jsonl.py` | 13 — line and array forms, field mapping, malformed input |
| `adapters/otel.py` | 17 — gen_ai conventions, both content shapes, status mapping, span selection |
| `adapters/sqlsource.py` | 11 — DB-API reads, batching, connection lifetime |
| `store/` | 28 × 2 backends — the repository contract |
| `core/sampling.py` | 57 — three modes, allocation properties, determinism, order-independence |
| `pipeline/ingest.py` | 21 — orchestration, dedup, rejection handling, freshness |
| `fixtures/generator.py` | 29 — determinism, distribution shape, cross-encoding identity |
| `cli.py` | 33 — commands, usage errors, report rendering |
| `embedding/` | 29 — protocol contract, determinism, cluster separability, live model |
| `classify/clustering.py` + `naming.py` | 47 — topic recovery, degenerate inputs, projection, c-TF-IDF |
| `classify/anomaly.py` | 19 — every kind, percentile thresholds, failed-call handling |
| `judge/` | 43 — fixture determinism, tolerant parsing, live model ordering |
| `classify/difficulty.py` | 46 — every injection shape, feature verdicts, adjudication |
| `store/annotations*.py` | 30 × 2 backends — the annotation contract |
| `classify/pipeline.py` | 23 — orchestration, caching, failure handling |
| `labeling/models.py` + `consistency.py` | 55 — confidence arithmetic, the self-consistency gate |
| `labeling/labeler.py` + `golden.py` | 48 — agreement, adversarial override, parsing, CoT fallback |
| `labeling/dedup.py` + `coverage.py` | 22 — cosine gate, deficit ordering |
| `store/evalcases*.py` | 24 × 2 backends — the eval case contract |
| `labeling/pipeline.py` | 22 — the four gates, routing, idempotency |
| `evaluate/scoring.py` + `target.py` | 44 — gating vs reporting, indeterminate, four fixture targets |
| `evaluate/runner.py` + `regression.py` | 43 — breakdowns, repeat-run stability, both-direction diffs |
| `evaluate/growth.py` | 8 — freshness from traffic time, unmeasurable is not zero |
| `cli.py` (phase 4) | 20 — target specs, report rendering |
| `curation/service.py` + `models.py` | 40 — attribution, actions, queue context, explorer |
| `curation/agreement.py` | 12 — raw vs kappa, undefined kappa, throughput |
| `curation/app.py` | 21 — the real Streamlit app, driven headlessly by AppTest |
| `store/reviews*.py` | 6 × 2 backends — the review contract |

## Test discipline

Record a failing test first, make the smallest change that passes it, then refactor with
the tests still green. Keep deterministic vectors for fingerprints. Mark synthetic
inputs as synthetic — here the schema enforces it.

Three tests were corrected during the build rather than the code being softened. Each is
a case where the assertion encoded an intuition the implementation was right to
contradict, and each is written up in `DECISIONS.md` (D7, D8, D9). Never weaken a test to
make a criterion pass; if a criterion turns out to be wrong, record why and stop.

Genuine implementation bugs found by the tests and fixed rather than worked around: a
percentile threshold that used `>=` and so marked a tie-heavy corpus entirely slow (D6);
a generator whose prompt space was small enough that 79% of its output deduplicated away
(D10); clustering raw 768-dimensional embeddings, which collapsed to 2 clusters at a
homogeneity of 0.01 (D16); and a cache-overwrite divergence between the two annotation
stores that only the shared contract suite could have caught (D18).

Further tests were corrected where the assertion was wrong rather than the code: D15 and
D17 in Phase 2, D25 in Phase 3. Acceptance runs — not unit tests — turned up a 40%
data-loss defect in golden answer generation (D24) and a dataset whose assertions almost no
model could satisfy (D29). The second of those also proved a claim in the Phase 3 evidence
too strong, and that document now carries the correction.

## Operating boundaries

Paid APIs, network egress beyond package installs and the `postgres:16` image pull,
real user data, deployment, and any external service all require explicit authorisation
and are not implied by any phase above. Phase 1 needs no model of any kind. Phases 2 and 3
use `embeddinggemma`, `nemotron-3-nano:4b` and `qwen3.5:9b` through a loopback Ollama; all
are local and free, and every test that needs them is skipped when the service is not
answering.
