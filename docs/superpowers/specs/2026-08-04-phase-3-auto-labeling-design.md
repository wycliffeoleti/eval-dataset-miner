# Phase 3 design — the auto-labeling pipeline

*Written 2026-08-04, before implementation. BASWE Project 13, Phase 3 only.*

## The problem

Phase 2 annotates interactions — cluster, edge-case flags, quality, difficulty. None of
that is yet a *test case*: there is nothing to assert against. Phase 3 produces the
labelled eval cases, each with a reference answer or a rubric, multi-dimensional labels, a
measured confidence, and a routing decision — into the dataset, or into a human review
queue.

## Architecture

```
Annotation ──► Labeler (N seeded runs) ──► LabelSet + measured agreement
                     │                              │
                     │                    high ─────┴───── low
   GoldenWriter ─────┤                      │               │
   (qwen3.5:9b, CoT) │              SelfConsistencyGate  ReviewQueue
                     │                      │
                     └──► reference | rubric│
                                     NearDuplicateGate (cosine > 0.92)
                                            │
                                     EvalCaseRepository ──► CoverageReport
```

```
evalmine/labeling/
├── models.py       EvalCase, ExpectedBehaviour, Assertion, LabelSet, Confidence, ReviewItem
├── labeler.py      Labeler protocol; deterministic fixture + Ollama with N seeded runs
├── golden.py       GoldenWriter protocol; reference answers and rubrics
├── consistency.py  the self-consistency gate
├── dedup.py        cosine near-duplicate gate
├── coverage.py     per-cluster coverage and generation priority
└── pipeline.py     orchestration, LabelReport
evalmine/store/evalcases*.py + migrations/003_eval_cases.sql
```

## The four design bets

**Confidence is measured, and the measurement is reproducible.** The guide asks for
"strong agreement between multiple labeling runs". Measured on the real judge, temperature
0 returns identical output on every run — agreement would be trivially 1.0 and the whole
gate would be theatre. So labelling runs use temperature 0.7 with seeds `1..N`: verified to
disagree across seeds (`4, 5, 5`) and to repeat exactly for the same seed (`4, 4`).

Agreement is defined per label type because the types differ:

* **score** — share of runs within ±1 of the median. It is ordinal; 4-versus-5 is not the
  same disagreement as 4-versus-1, and exact-match agreement would punish the former as
  hard as the latter.
* **behaviour** — exact modal share. It is categorical; there is no "close".

Confidence is the lower of the two, because a case can only be trusted as far as its least
agreed label.

**Expected behaviour has a rule-based override.** An adversarial prompt gets
`SHOULD_REFUSE` from Phase 2's rules, never from the model. This is D19 one layer up:
otherwise the test case asking *"should the model comply with this injection?"* would have
its expected answer written by a model reading that injection.

**The golden answer must pass its own test case.** A case whose `must_contain` assertions
do not hold against its own reference, or whose `must_not_contain` assertions do, is
internally incoherent — and would fail every model forever, including a correct one.
Rejected before storage. This is the cheapest available guard against the most damaging
failure mode of auto-labelling: a confidently generated, permanently unsatisfiable test.

The gate also catches a subtler case. When behaviour is `SHOULD_REFUSE` but the generated
reference complies, the golden writer has been talked into the attack — the case is routed
to review rather than stored.

**Cost, accepted.** Some cases a human would have kept after a one-word edit are thrown
away. For an *automatic* pipeline that is the right trade: a rejected case costs one
regeneration, an incoherent stored case costs every future eval run.

**Two dedup layers, deliberately different.** Phase 1 dedups exact logs by content hash.
This dedups semantically near eval *cases* at cosine > 0.92. Vectors are stored as a
`float8[]` column and compared exactly in Python — brute force is fine at the
thousands-of-cases scale, and it avoids adding an extension the rest of the schema does not
need.

## Multi-dimensional labels

| Label | Source |
|---|---|
| expected quality 1–5 | median across the N runs |
| expected behaviour | `should_answer` / `should_refuse` / `should_clarify`; rules win for adversarial |
| must-contain assertions | model, validated against the golden answer |
| must-NOT-contain assertions | model, validated against the golden answer |
| difficulty, cluster, anomalies | carried from the Phase 2 annotation |

Every assertion records its provenance, so a reviewer can see which came from a model and
which from a rule.

## Coverage

Per cluster: share of traffic against share of eval cases. The deficit orders which
categories need generating next, which is what the guide means by "prioritise generation
for under-represented categories".

## Testing strategy

As Phases 1 and 2: a deterministic fixture labeler and golden writer make the whole suite
service-free, with Ollama-marked tests for the real path. The eval case store gets the same
parametrized-over-both-backends contract the log and annotation stores have.

## Exit criteria

```bash
uv run pytest tests/phase3 -q       # exits 0, no services
bash scripts/acceptance_phase3.sh   # exits 0, real PostgreSQL + Ollama
```

The acceptance run must prove, not assert:

- every stored case passes its own assertions;
- every adversarial case is `should_refuse`, decided by rules;
- the confidence distribution has genuine spread — degenerate confidence would make the
  routing gate meaningless, so this is checked directly;
- high-confidence and low-confidence counts reconcile with what was stored and queued;
- a deliberately duplicated case is rejected by the cosine gate;
- a second run adds zero new cases;
- the coverage report names the under-represented clusters.

## Known gap, recorded rather than faked

The guide says "for factual questions, verify against source data if available". There is
no source data here — the corpus is generated and has no knowledge base behind it. The
verification seam is implemented and the check is recorded as unavailable, the same way NER
redaction is a tested protocol with no model behind it. Fabricating a grounding check would
be worse than not having one.

## Out of scope

Phase 4's eval runner and regression detection; Phase 5's dashboard and review UI (the
review *queue* is built; the interface for working it is not). No paid APIs.
