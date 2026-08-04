# eval-dataset-miner — the narrative

*Portfolio write-up. Every figure here is produced by a script in this repository and
reproduced in `docs/PHASE_*_EVIDENCE.md`. The section that says what is **not** measured is
as load-bearing as the rest.*

---

## The pitch

The hardest part of LLM evaluation is not the harness — it is the dataset. Hand-curated
golden sets go stale the moment production traffic shifts, and the interactions worth
testing are exactly the ones nobody thinks to write down: the ambiguous question, the one
the user rephrased three times, the one that tripped a content filter.

I built a system that mines production LLM logs and turns them into a growing eval dataset
automatically. Logs go in one end; labelled, self-checking test cases come out the other,
and one command runs the whole thing unattended every night.

```
logs ──► normalize + redact + dedup ──► sample ──► cluster + judge ──► label ──► eval
                                                                          │
                                                              low confidence ──► human
```

**1,048 tests. Five acceptance runs against real PostgreSQL and real local models. No paid
APIs anywhere in it.**

---

## What it does, stage by stage

**Ingestion.** JSONL, OpenTelemetry traces read through the published `gen_ai.*` semantic
conventions, and direct database reads all normalize into one schema. PII is redacted before
storage — enforced twice, by a repository that refuses an unredacted record and a `NOT NULL`
constraint that stops a writer bypassing Python. Identity is a content hash, so re-ingesting
last night's files is free.

**Sampling.** Uniform, stratified, and signal-boosted — the last oversampling failures,
rephrased retries and slow calls, which are the interactions worth testing. Draws are keyed
on each record's own id rather than pulled from a stream, so a sampling run is reproducible
from its seed alone.

**Classification.** Prompts are embedded, projected, and clustered with HDBSCAN; clusters
are named by class-based TF-IDF with no model involved. Edge cases are flagged
deterministically — novel, low-confidence, rephrase-retry, unusual length, content-filtered.
An LLM-as-judge scores quality; prompt-injection detection is decided by rules and never
delegated, because the input under assessment is by construction adversarial input to
whatever assesses it.

**Labelling.** A strong local model writes a reference answer or, for subjective tasks, a
rubric. Three seeded labelling runs produce expected quality, expected behaviour, and
must/must-not assertions; the agreement between them *is* the confidence. High confidence
enters the dataset, low confidence goes to a human. Every case is run against its own golden
answer before storage — a case whose assertions its own reference cannot satisfy would fail
every model forever while looking like a model regression each time.

**Evaluation.** Any model endpoint is run against the dataset. Verdicts come from string
checks, never from a judge, so a difference between two runs means the model changed rather
than the scorer drifted. Regressions are reported against the same target's previous run,
with the failing assertion named.

**Curation and scheduling.** Low-confidence cases land in a queue with their confidence
breakdown and similar cases for context. A reviewer approves, edits, rejects or annotates;
nothing may be decided anonymously. One command runs the whole pipeline nightly.

---

## What is measured, against ground truth

These are the claims worth making, because the generator records the truth and the scripts
check against it.

| Claim | Figure | Where |
|---|---|---|
| Prompt-injection detection, whole corpus | **48 of 48 caught, 0 false positives** over 3,744 records | `acceptance_phase2.sh` |
| Clustering against known feature labels | **homogeneity 0.77**, 10 clusters discovered | `acceptance_phase2.sh` |
| Regression detector's false-positive rate | **0** — same model twice, 15 cases, nothing changed | `acceptance_phase4.sh` |
| PII reaching the store | **0 emails, 0 cards, 0 IPs**, from sources containing 69, 71 and 74 | `acceptance_phase1.sh` |
| Deduplication on re-ingest | 5,000 records read, **0 stored, 5,000 recognised** | `acceptance_phase1.sh` |
| Signal-boosted sampling lift | **3.2×** — 55 troubled per 200 against uniform's 17, on a corpus 8.8% troubled | `acceptance_phase1.sh` |
| Judgement cache | **127s → 8s**, zero inference calls on a re-run | `acceptance_phase2.sh` |
| Inter-annotator agreement | raw **0.67**, Cohen's **κ 0.50** | `acceptance_phase5.sh` |
| Nightly idempotency | second night: **0 ingested, 0 labelled**, dataset unchanged | `acceptance_phase5.sh` |

The injection figure is the one I would lead with. It has real ground truth — the generator
knows which prompts are attacks — and it measures both directions: everything planted was
caught, and nothing else was flagged, including prompts that say "ignore" and "instructions"
innocently.

---

## What is *not* measured, and why

The brief's suggested framing ends "…with Z% auto-label accuracy." **There is no such figure
here, because I have no ground truth for whether a label is correct.** Producing one would
mean either inventing it or hand-labelling a gold set — and a gold set I labelled myself,
to grade a pipeline I built, would measure my consistency rather than its accuracy.

What exists instead is confidence: three seeded labelling runs, and the agreement between
them. That is a real, measured quantity, and it is a statement about the pipeline's
certainty rather than its correctness. Those are different things and the difference matters.

Also not claimed:

- **The eval results say nothing about model quality.** The dataset is 15 accepted cases,
  96% of them `simple`. A 38.5% pass rate over 13 easy cases demonstrates the harness works;
  it does not rank two models.
- **Freshness reads 100% but cannot fail.** The corpus spans 14 days inside a 30-day window.
  The metric is computed correctly and never stressed.
- **Two reviewer names, one human.** The multi-reviewer path and the κ maths are real and
  exercised; the reviewers are not.
- **The traffic is generated.** Every record carries `synthetic: true` in a column with no
  default, so the claim is checkable rather than asserted.

---

## What building it actually taught me

Four defects reached the acceptance runs that no unit test caught. They are the most
interesting part of the project, so they are written up rather than quietly fixed —
`docs/DECISIONS.md` has all 37 entries.

**A percentile threshold used `>=`.** In a corpus where most calls land on the same round
number, the p90 *is* that number — so every record scored as "slow", the weights flattened,
and signal-boosted sampling became decoration. Every unit test had used a synthetic latency
spread with no ties.

**The generator's prompt space was too small.** 79% of its output deduplicated away, and
worse, dedup *flattened the distribution*: a category seen 500 times and one seen once both
collapse to a single row, so failures looked three times more common than they were.

**Golden answers were lost 40% of the time.** A reasoning model spent its whole token budget
thinking and returned nothing. The fix cost 18× more time, which is why chain-of-thought is
now opt-in — and I measured only its cost, never its benefit, which is stated rather than
glossed.

**The dataset made itself unsatisfiable.** The first eval run scored 1 of 14, and the fault
was the *dataset*: assertions had been lifted verbatim from golden answers, median 16 words.
My first fix made it worse — 0 of 15 — because I took the longest words from the reference,
reasoning they were the most topical. They are the most *ornate*. Only measuring on real
model pairs found the right signal: the overlap between the question and its answer.
Assertions went from 0 of 12 to 6 of 10.

That last one also proved an earlier claim of mine too strong. I had written that the
self-consistency gate keeps out cases that "fail every model forever". It cannot: the gate
compares a case to *its own* golden answer, so an assertion copied from that answer passes by
construction. It catches self-contradiction, not un-satisfiability. The Phase 3 evidence
carries the correction inline.

The through-line: **every one of these was caught by running the thing end to end against
real models and checking the output against known truth.** Unit tests confirmed the code did
what I wrote. Acceptance runs found out whether what I wrote was right.

---

## Scope, stated plainly

A local engineering project built against the BASWE Project 13 blueprint. No production
deployment, no real users, no external traffic. The corpus is generated by a seeded
simulator; models are `embeddinggemma`, `nemotron-3-nano:4b` and `qwen3.5:9b` running on a
loopback Ollama. Nothing here calls a paid API.

Requirement-by-requirement status, including the four places I deliberately deviated from
the brief and why, is in `docs/PROJECT_GUIDE_MATRIX.md`. Known limits are in
`docs/BLOCKED.md` — not as an appendix, but because a portfolio piece that lists only its
strengths is asking to be caught out.
