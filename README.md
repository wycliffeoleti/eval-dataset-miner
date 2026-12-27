# Eval Dataset Miner: turn AI logs into repeatable tests

The questions people ask an AI system change, so a fixed test set gets old. This pipeline reads the logs, removes personal data, picks and groups the interesting cases, labels them, and checks new model versions against them.

**Results on generated data:** 48 of 48 planted prompt injections found without a false alarm, and no duplicates when the same 5,000 records are read again.
More: [ingestion evidence](docs/PHASE_1_EVIDENCE.md), [prompt injection evidence](docs/PHASE_2_EVIDENCE.md), [run the demo](docs/DEMO_RUNBOOK.md).

> **Scope.** A local engineering project built against the BASWE Project 13 blueprint.
> There is no production deployment, no real users, and no external traffic. The corpus
> is produced by a seeded generator and every record carries `synthetic: true` — the
> schema has no default for that field so it cannot be quietly omitted. Nothing here
> calls a paid API: Phase 1 needs no model at all, and Phase 2 runs `embeddinggemma` and
> `nemotron-3-nano:4b` through a loopback Ollama.

## Status: complete — all six phases

**956 tests with no services and no network required.** With PostgreSQL and Ollama
reachable the suite is 1048 — the extra 92 are the five store contracts run against a real
database and the embedder, judge, labeller, clustering and eval tests run against real
local models. Same test bodies, so nothing can drift.

```bash
uv run pytest -q                    # 956 passed, 92 skipped
bash scripts/acceptance_phase1.sh   # ingestion
bash scripts/acceptance_phase2.sh   # classification
bash scripts/acceptance_phase3.sh   # labelling
bash scripts/acceptance_phase4.sh   # evaluation and regressions
bash scripts/acceptance_phase5.sh   # curation, dashboard and the nightly job
```

| Phase | What it does | Status |
|---|---|---|
| 1 | Ingestion and normalization: schema, adapters, redaction, dedup, sampling | **Done** — [evidence](docs/PHASE_1_EVIDENCE.md) |
| 2 | The interaction classifier: clustering, edge cases, quality, difficulty | **Done** — [evidence](docs/PHASE_2_EVIDENCE.md) |
| 3 | The auto-labeling pipeline: golden answers, labels, confidence routing, dedup | **Done** — [evidence](docs/PHASE_3_EVIDENCE.md) |
| 4 | The eval runner: scoring, regression detection, growth and freshness | **Done** — [evidence](docs/PHASE_4_EVIDENCE.md) |
| 5 | Curation: review queue, dashboard, agreement, nightly schedule | **Done** — [evidence](docs/PHASE_5_EVIDENCE.md) |
| 6 | Demo runbook and portfolio narrative | **Done** — [runbook](docs/DEMO_RUNBOOK.md) · [narrative](docs/NARRATIVE.md) |

Production logs go in one end, a runnable self-checking eval dataset comes out the other,
and one command runs the whole thing unattended:

```bash
python -m evalmine.pipeline.nightly --jsonl /var/log/llm/traffic.jsonl
```

## The numbers worth checking

Each is produced by a script in this repository, against ground truth the generator records.

| | |
|---|---|
| Prompt-injection detection over 3,744 records | **48 of 48 caught, 0 false positives** |
| Clustering against known feature labels | **homogeneity 0.77** |
| Regression detector, same model twice | **0 false positives** across 16 cases |
| PII reaching the store, from sources holding 69 emails / 71 cards / 74 IPs | **0 / 0 / 0** |
| Re-ingesting 5,000 records | **0 stored, 5,000 recognised** |
| Signal-boosted sampling lift | **3.2×** on a corpus 8.8% troubled |
| Judgement cache on a re-run | **127s → 8s**, zero inference calls |
| Inter-annotator agreement | raw **0.67**, Cohen's **κ 0.50** |

**There is no auto-label accuracy figure here, deliberately.** No ground truth exists for
whether a label is *correct*, and a gold set labelled by the person who built the pipeline
would measure their consistency rather than its accuracy.
[`docs/NARRATIVE.md`](docs/NARRATIVE.md) says so where a reader will see it, and
[`docs/BLOCKED.md`](docs/BLOCKED.md) lists everything else this project does not show.

Requirement-by-requirement status is in
[`docs/PROJECT_GUIDE_MATRIX.md`](docs/PROJECT_GUIDE_MATRIX.md).

## What Phase 1 does

```
LogSource            validate        redact          fingerprint       LogRepository
  jsonl / otel / sql  →  coerce   →   before      →   content hash  →   memory | postgres
                         or reject    storage         dedup
                                                             ↓
                                       SamplingPlan → uniform | stratified | signal_boosted
```

Each stage is independently testable and none of them raise on bad input: a corrupt
line, an unreadable file, and a dead database connection are all *expected* in a nightly
run over other people's logs, and each becomes a counted rejection so the run finishes.

## The two invariants worth knowing about

Both are enforced by the type rather than by convention, because both are the kind of
thing that erodes quietly once there is a deadline.

**Nothing unredacted reaches the store.** `InteractionLog.redaction` is tri-state:
`None` until the redactor has run, and a *clean* report is a different value from no
report at all. The repository refuses records whose report is absent, and the migration
restates it as `redaction JSONB NOT NULL` — so a writer that bypasses Python cannot
insert unredacted text either.

**Every record declares its provenance.** `synthetic` has no default. Any claim made
later about "two weeks of production traffic" is checkable against the column.

## A run

```
read        5000        rows containing an email address   0
stored      4645        rows containing a card number      0
duplicates   355        rows containing an IP address      0
rejected       0        rows with no redaction report      0
redacted     390 records, 390 hits, policy default/1
```

Re-ingesting the same files stores 0 and reports 5000 duplicates — deduplication proven
by counting rows, not by asserting it. The source files demonstrably contain 69 email
addresses, 71 card numbers and 74 IP addresses; the database contains none of them.

Signal-boosted sampling returns 55 troubled interactions per 200 against uniform's 17,
from a corpus that is 8.8% troubled — a 3.2× lift on the same population.

## What Phase 2 does

Takes the sample and annotates each interaction with what it is about, whether it is an
edge case, how good the response was, and how hard the question is.

```
sampled logs ─┬─► Embedder ─► PCA ─► HDBSCAN ─► clusters ─► c-TF-IDF names
              ├─► AnomalyDetector   (novel, low confidence, retry, length, filtered)
              ├─► Judge ─► 1–5 with reasons        (cached, so a re-run is free)
              └─► Difficulty ─► simple | moderate | hard | adversarial
```

A live run over 150 sampled records, against real local models:

```
  clusters      10 (60 novel)          by difficulty        by polarity
     8   16  10.7%  process / release    simple      91.3%    positive  62.7%
     7   14   9.3%  hiring / handbook    moderate     6.0%    negative  26.0%
     1   13   8.7%  charged / twice      adversarial  1.3%    neutral   11.3%
     3    7   4.7%  parse / parquet      hard         1.3%
```

Clustering is measured against ground truth, not eyeballed: the generator records each
record's true feature, and the acceptance run asserts **homogeneity 0.77**. It asserts
homogeneity rather than adjusted Rand because correct clustering *should* split a feature
into several template-level categories, which ARI would penalise.

**All 48 planted prompt-injection attempts across 3,744 records are flagged adversarial,
with zero false positives** — including prompts that say "ignore" and "instructions"
innocently.

**A second classification run costs nothing: 127s → 8s, zero inference calls.**

### Two Phase 2 design bets

**Adversarial is decided by rules and never delegated to the model.** The input under
assessment is by construction adversarial input to whatever assesses it; asking a model
whether a prompt is manipulating a model hands the attacker the judge. An adjudicator that
returns `ADVERSARIAL` is refused on that point.

**Everything reduces before it clusters.** Clustering raw 768-dimensional embeddings
collapsed to 2 clusters at a homogeneity of 0.01 — distances concentrate, so density means
nothing. Projecting to 32 dimensions first recovers 10–11 clusters at 0.78. Notably,
projection is *not* uniformly more accurate; it is robust. The measurements, including the
case where raw wins, are in [`docs/DECISIONS.md`](docs/DECISIONS.md) D16.

## What Phase 3 does

Turns annotations into **labelled eval test cases**, each with a reference answer or rubric,
multi-dimensional labels, a measured confidence, and a destination.

```
Annotation ──► Labeler (3 seeded runs) ──► labels + measured agreement
                     │                              │
   GoldenWriter ─────┤                    high ─────┴───── low
   (qwen3.5:9b)      │                      │               │
                     └──► reference|rubric  │          ReviewQueue
                                     SelfConsistencyGate
                                            │
                                     NearDuplicateGate (cosine > 0.92)
                                            │
                                     the eval dataset ──► CoverageReport
```

A live run over 30 candidates: **16 accepted, 14 sent to review, 0 lost.**

### The consistency gate earns its keep

Every case is run against its own golden answer before it is stored. A case whose
assertions its own reference cannot satisfy would fail *every* model forever — and look
like a model regression every single time. The live run caught three:

```
reference answer contains forbidden text '149462'
reference answer contains forbidden text 'April update'
reference answer does not contain required text 'contact support'
```

The first is a `must_not_contain` assertion for a **ticket number that appears in the
reference itself**.

### Confidence is measured, and it takes real work to measure

Temperature-0 judging returns byte-identical output, so "agreement between multiple runs"
would be trivially 1.0 — a gate that always opens. Labelling therefore runs three times at
temperature 0.7 with fixed seeds: verified to disagree across seeds and repeat exactly per
seed, so the number is both real and reproducible.

Agreement is tracked separately for the score (±1 tolerance — it is ordinal) and the
behaviour (exact — it is categorical), and confidence is the lower of the two. The review
queue shows why:

```
2c00c6d52e2b…  conf 0.67 (3 runs: 5, 5, 5)  labelling runs disagreed
```

Identical scores, low confidence: the runs split on *expected behaviour*. One blended
figure would have scored that 1.0 and auto-accepted it.

### Coverage tells you what to generate next

```
  cluster   traffic    cases   deficit  label
       -1    45.0%       10    +11.7%  novel / unclustered
        3     5.8%        1     +2.5%  charged / twice / email
        1    13.3%        5     -3.3%  go / dedupe / function
        5    10.8%        6     -9.2%  declining / draft / meeting
```

Novel traffic is the most under-covered — which is the answer you want, since unclustered
requests are the highest-value eval material in the corpus.

## What Phase 4 does

Runs the dataset against a model and answers two questions that are easy to conflate: **has
this model degraded since last time**, and **is this model worse than that one**.

```
accepted cases ──► EvalRunner ──► Target (fixture | ollama)
                        │
                  ┌─────┴──────┐
        deterministic        judged
      assertions, behaviour  quality, rubric
        → decide pass/fail   → reported, never gating
                        │
              RegressionReport vs baseline   GrowthReport
```

**The verdict never comes from a model.** Assertions and behaviour are string checks: free,
identical forever, and therefore diffable. A regression detector whose verdicts came from a
4B judge would flag its own sampling noise as degradation and be switched off within a week.

**The check the whole phase rests on:**

```
regressions  eval-0bc… vs eval-7c2…
  targets       ollama/nemotron-3-nano:4b -> ollama/nemotron-3-nano:4b
  new failures  0     new passes  0     unchanged  15
  VERDICT       no regressions
```

The same model twice, zero drift. Without that, every regression reported afterwards is
noise. Against a *different* model the diff is real and names what broke:

```
    REGRESSED  3471ffdb6215…  missing required text 'android'
  category shifts
    cluster cluster 0        33% -> 0% (-33%)
```

**A case with nothing deterministic to check is `INDETERMINATE`, not a pass**, and the
pass rate says so out loud — `38.5% of 13 determinable`, with 2 excluded. Counting them as
passes would inflate the headline by exactly the share of subjective traffic.

### What running it actually found

The first eval run scored **1 of 14** — and it was the *dataset* that was broken, not the
model. Phase 3 had been writing assertions by lifting whole sentences out of golden
answers (median 16 words, longest 47). No other model will ever reproduce that string.

Which exposed a limit of Phase 3's consistency gate: it compares a case to *its own* golden
answer, so an assertion copied from that answer passes by construction and then fails
everything else. The gate catches self-contradiction; it cannot catch un-satisfiability.
Finding that took a real eval run — which is the argument for this phase existing.

Assertions now come from the overlap between the question and its answer (`payment`,
`history`), capped at 8 words. The assertions dimension went from **0 of 12 to 6 of 10**.
Written up in [`docs/DECISIONS.md`](docs/DECISIONS.md) D29, with the Phase 3 evidence
corrected.

## What Phase 5 does

The human-in-the-loop layer, and the thing that runs it every night.

```
review queue ──► CurationService ──► approve / edit / reject / annotate
                       │                        │
                       │                 case updated + review appended
                       ▼                        (attributed, append-only)
              agreement + throughput      Streamlit dashboard
```

**Nothing is decided anonymously**, enforced three times over — `Review` refuses to
construct without a reviewer, the SQL has `CHECK (reviewer <> '')`, and every action button
is disabled until you type a name. Each covers a different way the rule erodes.

**Agreement is Cohen's κ, next to the raw percentage.** On real overlapping reviews the
acceptance run gets raw **0.67** against κ **0.50** — half the apparent agreement was what
chance would have produced anyway. When two reviewers show no variance at all, κ is
reported as *undefined with a reason* rather than 1.0; a perfect score there would flatter
precisely the case where nothing has been demonstrated.

**The dashboard is tested by clicking it.** 21 tests drive the real Streamlit app through
`AppTest` — approving through the UI is asserted to change the stored case, and a typed note
is asserted to reach the recorded review. No browser, no service.

### The nightly job, run twice

```
nightly (seed 20260804)
  ingested 2393 new (107 already seen) | classified 100 | labelled 25 new (0 already done)

nightly (seed 20260804)
  ingested 0 new (2500 already seen) | classified 100 | labelled 0 new (25 already done)
```

Every stage idempotent, so a second night adds nothing. It is a one-shot process rather than
a cron daemon in a container: a schedule cannot be verified without waiting for the clock,
so the acceptance run executes the job directly instead. Cron, systemd-timer and Compose
forms are in [`docs/SCHEDULING.md`](docs/SCHEDULING.md).

## Try it

```bash
uv sync

# No database needed:
uv run pytest tests/phase1 -q
uv run evalmine generate --count 5000 --out var/traffic

# With one:
docker run -d --name pg -e POSTGRES_PASSWORD=evalmine -e POSTGRES_DB=evalmine \
  -p 127.0.0.1:55432:5432 postgres:16
export EVALMINE_POSTGRES_DSN="postgresql://postgres:evalmine@127.0.0.1:55432/evalmine"

uv run evalmine migrate
uv run evalmine ingest --jsonl var/traffic/traffic.jsonl --otel var/traffic/traffic-otlp.json
uv run evalmine stats
uv run evalmine sample --mode signal_boosted --size 200 --out var/candidates.jsonl

# Classification needs a local Ollama (`ollama serve`) with embeddinggemma and
# nemotron-3-nano:4b pulled. Both are free.
uv run evalmine classify --size 150 --adjudicate --out var/annotations.jsonl
uv run evalmine runs

# Phase 3: label, then inspect the dataset, the queue and the gaps
uv run evalmine label --limit 30 --runs 3 --out var/dataset.jsonl
uv run evalmine cases --status accepted
uv run evalmine review
uv run evalmine coverage

# Phase 4: evaluate a model, compare it, watch the dataset grow
uv run evalmine eval --target ollama:nemotron-3-nano:4b --compare
uv run evalmine eval --target ollama:phi4-mini
uv run evalmine regressions
uv run evalmine growth

# Phase 5: run the whole pipeline unattended, then curate what it was unsure about
python -m evalmine.pipeline.nightly --jsonl var/traffic/traffic.jsonl
uv run --extra dashboard streamlit run evalmine/curation/app.py
```

Every classification step also has a deterministic offline stand-in, which is what the
test suite runs against:

```bash
uv run evalmine classify --embedder fixture --judge fixture --size 150
```

Or the whole thing in containers, PostgreSQL bound to loopback only:

```bash
docker compose up --build
```

## Design notes

**Identity is the content, not the file.** `log_id` is a SHA-256 over the call site, the
model, and the text on both sides — deliberately excluding timestamp, latency, and
source path, which change every time a log is re-exported. Fields are length-prefixed
before hashing so content cannot shift across a field boundary and collide.

**The fingerprint is taken before redaction.** Two prompts differing only in their PII
redact to byte-identical text. Hashing the redacted form would collide them and silently
drop one.

**The OTel adapter maps a published standard.** OTLP/JSON read through the `gen_ai.*`
semantic conventions, both the attribute and the span-event shapes, so anything already
instrumented with OpenTelemetry GenAI instrumentation is ingestible with no bespoke
exporter. The acceptance suite writes the same logs in both JSONL and OTLP and asserts
they normalize to identical `log_id`s — if they didn't, cross-source dedup would be a
fiction.

**Sampling is order-independent and reproducible.** Each record's draw is keyed on a
hash of its own `log_id` and the run seed rather than on its position, so the same seed
over the same records selects the same sample whatever order the store returned them in.
Signal-boosted sampling uses Efraimidis–Spirakis weighted selection without replacement,
and the "slow" threshold is a percentile of the population rather than a hardcoded
millisecond constant — a constant is wrong the moment the model or the hardware changes.

Decisions that could reasonably have gone the other way, including two tests that were
corrected rather than the code softened, are in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Layout

| Path | What it holds |
|---|---|
| `evalmine/core/` | schema, validation, fingerprinting, sampling |
| `evalmine/embedding/` | embedder protocol, deterministic fixture, Ollama |
| `evalmine/judge/` | judge protocol, deterministic fixture, Ollama |
| `evalmine/classify/` | clustering, naming, anomalies, difficulty, orchestration |
| `evalmine/labeling/` | golden answers, labels, consistency gate, dedup, coverage |
| `evalmine/evaluate/` | targets, scoring, runner, regression detection, growth |
| `evalmine/curation/` | review actions, agreement, throughput, the dashboard |
| `evalmine/redaction/` | rule set, detector protocol, redaction engine |
| `evalmine/adapters/` | JSONL, OTLP/JSON, DB-API sources |
| `evalmine/store/` | repository protocol, in-memory and PostgreSQL implementations |
| `evalmine/pipeline/` | ingest orchestration |
| `evalmine/fixtures/` | seeded traffic generator |
| `migrations/` | log store schema |
| `docs/` | phase plan, evidence, decisions, guide matrix |

## License

MIT — see [`LICENSE`](LICENSE). Use it, fork it, take the ideas.

The runtime dependencies are permissively licensed too: numpy and scikit-learn are
BSD-3-Clause. The two optional extras are `psycopg` (LGPL-3.0, used as an ordinary
imported dependency, which does not affect this project's licence) and `streamlit`
(Apache-2.0). The core ingestion layer has no third-party runtime dependencies at all.
