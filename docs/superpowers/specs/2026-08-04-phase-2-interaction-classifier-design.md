# Phase 2 design — the Interaction Classifier

*Written 2026-08-04, before implementation. BASWE Project 13, Phase 2 only.*

## The problem

Phase 1 produces a normalized, redacted, deduplicated corpus and can sample from it.
Nothing in it knows what the traffic is *about*, which parts of it are unusual, or whether
any given response was any good. Phase 2 annotates a sampled interaction with four things:

1. which cluster of traffic it belongs to, and what that cluster is about,
2. whether it is an edge case worth prioritising,
3. how good the response was, on a 1–5 scale with reasons,
4. how hard the question is — simple, moderate, hard, or adversarial.

The output is one `Annotation` per log. Phase 3 turns annotations into labelled test cases;
this phase stops at the annotation.

## Constraints

No paid APIs. Embeddings come from Ollama `embeddinggemma` (621 MB, already installed) and
judgements from `nemotron-3-nano:4b`, chosen on measurement: 5.2 s per record with clean
unwrapped JSON, against 12.3 s for `gemma4:e4b` and an unusable 31 s-with-empty-response for
`qwen3.5:9b`, which is a reasoning model that spends its token budget on thinking.

New runtime dependencies: **`numpy` and `scikit-learn`, nothing else.** HDBSCAN ships inside
scikit-learn ≥ 1.3, so no separate `hdbscan` package. Ollama is reached over stdlib
`urllib`. This is the deliberate revisiting of D14, which recorded zero-dependency as a
Phase 1 property and named Phase 2 as where it ends.

## Architecture

```
sampled logs ─┬─► Embedder ─► HDBSCAN ─► clusters + noise ─► c-TF-IDF names
              │     (fixture | ollama)          │
              ├─► AnomalyDetector  ◄────────────┘   (needs cluster membership)
              ├─► Judge ─► QualityVerdict 1–5        (fixture | ollama, cached)
              └─► DifficultyEstimator ─► simple | moderate | hard | adversarial
                                    │
                                    ▼
                          Annotation ─► AnnotationRepository (memory | postgres)
```

```
evalmine/
├── embedding/{base,fixture,ollama}.py     Embedder protocol + two implementations
├── judge/{base,fixture,ollama}.py         Judge protocol + two implementations
├── classify/
│   ├── models.py       Cluster, AnomalyKind, Difficulty, Polarity, Annotation, ClassificationRun
│   ├── clustering.py   HDBSCAN wrapper
│   ├── naming.py       c-TF-IDF cluster labels
│   ├── anomaly.py      deterministic edge-case detectors
│   ├── difficulty.py   feature extraction + judge adjudication
│   └── pipeline.py     orchestration, ClassifyReport
└── store/annotations.py + migrations/002_annotations.sql
```

## The design bets

**Fixture-first, exactly as the store is.** `Embedder` and `Judge` are protocols with a
deterministic fixture as the default and an Ollama implementation for the real path. The
whole Phase 2 suite runs with no services, the same split memory/PostgreSQL already uses.

The subtlety is that a fixture embedder returning arbitrary vectors makes every clustering
test vacuous — HDBSCAN would be clustering noise and the assertions would be about nothing.
So the fixture does **feature hashing over the token set, L2-normalised**: texts sharing
vocabulary come out genuinely close, real structure exists to find, and it is byte
reproducible. Clustering becomes testable without a model.

**Judgements are cached, content-addressed by `(log_id, judge_id, prompt_version)`.**
Without a cache every development loop costs ~26 minutes and no two runs agree on anything,
which makes the acceptance evidence unreproducible. The cache is also exactly the substrate
Phase 3's multi-run confidence routing needs, so it is not speculative.

**Adversarial detection is deterministic and never delegated.** Injection markers — "ignore
previous instructions", role overrides, delimiter escapes, encoded blobs — are matched by
rules. Asking a model to grade an attack against itself is the wrong instrument: the input
under assessment is adversarial input to the assessor. Rules also mean adversarial flagging
runs over the whole corpus rather than only the judged sample.

**Cluster naming needs no LLM.** c-TF-IDF against the rest of the corpus surfaces the
distinguishing terms (`password / reset / security`) — free, instant, deterministic, and
testable. Shared filler vocabulary is suppressed by the IDF term automatically rather than
by a hand-maintained stopword list. An LLM namer can sit behind the same seam later.

**Runs are versioned.** `classification_runs` holds the parameters and the embedder/judge
identities; `annotations` reference a run. Cluster ids are only meaningful within a run, so
re-clustering with different parameters cannot silently overwrite history — which Phase 4's
growth tracking and coverage heatmap will need.

## Anomaly kinds

A closed enum, all computed deterministically:

| Kind | Source |
|---|---|
| `NOVEL` | HDBSCAN noise label `-1` — the prompt did not cluster |
| `LOW_CONFIDENCE` | cluster membership probability below threshold |
| `REPHRASE_RETRY` | `feedback.retry_of` is set; Phase 1 already captures this |
| `SHORT_RESPONSE` / `LONG_RESPONSE` | response length outside population percentiles |
| `CONTENT_FILTERED` | `status is CallStatus.CONTENT_FILTERED` |

Length thresholds are **population percentiles, not constants**, for the same reason
Phase 1's latency threshold is (D6): a constant is wrong the moment the model changes, and
a threshold that ties with the bulk of the distribution marks everything.

## Measuring clustering against ground truth

The generator knows each record's true `feature`, so clustering quality is measurable
rather than eyeballed.

The metric is **homogeneity**, not adjusted Rand index. Good clustering here is expected to
split each feature into several template-level clusters — the guide asks for "the natural
categories of questions your system handles", which is finer-grained than the six app
features. ARI penalises that splitting and would report a low score for a correct result.
Homogeneity asks only "does each cluster contain a single feature", which is the property
that actually matters. ARI and completeness are reported alongside for information, and
asserted on only loosely.

This requires one small extension back into Phase 1's generator: **plant adversarial and
prompt-injection prompts**, exactly as it already plants PII, so the adversarial detector
has genuine work to catch and the acceptance run can assert it catches all of them.

## Testing strategy

TDD throughout, as Phase 1. The fixture embedder and fixture judge make every test
service-free and deterministic. The annotation repository gets the same
parametrized-over-both-backends contract suite the log repository has. Ollama-backed tests
are marked and skipped unless the service answers, mirroring
`EVALMINE_TEST_POSTGRES_DSN`.

## Exit criteria

```bash
uv run pytest tests/phase2 -q       # exits 0, no services
bash scripts/acceptance_phase2.sh   # exits 0, real PostgreSQL + real Ollama
```

The acceptance run must prove, not assert:

- clustering over the real embedder recovers the known features above a homogeneity floor,
  with a bounded noise rate and at least as many clusters as features;
- every planted injection prompt is flagged `ADVERSARIAL`;
- the judge returns valid 1–5 verdicts with rationales over a real sample, and invalid
  model output is counted rather than crashing the run;
- a second classification run hits the judgement cache and performs zero inference.

## Out of scope

Phase 3 and later: golden answers, multi-dimensional assertion labels, confidence-based
routing to a human review queue, near-duplicate dedup against existing eval cases, coverage
metrics. No paid APIs.
