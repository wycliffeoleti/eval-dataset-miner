# eval-dataset-miner

Turns production LLM logs into a growing, production-representative eval dataset.

The hard part of LLM evaluation is not the harness, it is the dataset. Hand-curated
golden sets go stale the moment traffic shifts, and the interactions worth testing —
the ambiguous ones, the ones the user rephrased three times, the ones that tripped a
content filter — are exactly the ones nobody thinks to write down. This project treats
the eval dataset as a *data supply problem*: mine what already happened.

> **Scope.** A local engineering project built against the BASWE Project 13 blueprint.
> There is no production deployment, no real users, and no external traffic. The corpus
> is produced by a seeded generator and every record carries `synthetic: true` — the
> schema has no default for that field so it cannot be quietly omitted. Nothing here
> calls a paid API: Phase 1 needs no model at all, and Phase 2 runs `embeddinggemma` and
> `nemotron-3-nano:4b` through a loopback Ollama.

## Status: Phases 1 and 2 complete

**582 tests with no services and no network required.** With PostgreSQL and Ollama
reachable the suite is 640 — the extra 58 are the two store contracts run against a real
database and the embedder, judge and clustering tests run against real local models. Same
test bodies, so nothing can drift.

```bash
uv run pytest -q                    # 582 passed, 58 skipped
bash scripts/acceptance_phase1.sh   # ingestion, end to end against PostgreSQL 16
bash scripts/acceptance_phase2.sh   # classification, against PostgreSQL and Ollama
```

| Phase | What it does | Status |
|---|---|---|
| 1 | Ingestion and normalization: schema, adapters, redaction, dedup, sampling | **Done** — [evidence](docs/PHASE_1_EVIDENCE.md) |
| 2 | The interaction classifier: clustering, edge cases, quality, difficulty | **Done** — [evidence](docs/PHASE_2_EVIDENCE.md) |
| 3–6 | Golden answers, eval runner, curation dashboard, demo | Not built |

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
| `evalmine/redaction/` | rule set, detector protocol, redaction engine |
| `evalmine/adapters/` | JSONL, OTLP/JSON, DB-API sources |
| `evalmine/store/` | repository protocol, in-memory and PostgreSQL implementations |
| `evalmine/pipeline/` | ingest orchestration |
| `evalmine/fixtures/` | seeded traffic generator |
| `migrations/` | log store schema |
| `docs/` | phase plan, evidence, decisions, guide matrix |
