# Phase 1 evidence — the log ingestion and normalization layer

**Exit criterion:** `uv run pytest tests/phase1 -q` exits 0 **and**
`bash scripts/acceptance_phase1.sh` exits 0. **Both met.**

```
323 passed, 28 skipped        # default: no services running
351 passed                    # with EVALMINE_TEST_POSTGRES_DSN set
```

The 28 skips are the PostgreSQL half of the repository contract, which runs only when a
database is reachable. They are the *same test bodies* as the in-memory half, not a
weaker set — the fixture is parametrized over both implementations, so neither can drift
from the other.

## Guide requirements

| Guide requirement (Phase 1) | Where | Evidence |
|---|---|---|
| Schema: user prompt, system prompt, model, raw response, latency, token counts, feedback signals, feature, timestamp | `core/models.py`, `migrations/001_logs.sql` | Full round-trip through both stores in `test_repository.py` |
| Normalize across all call sites into one format | `core/validation.py` | The same interaction written as JSONL and as OTLP produces identical `log_id`s (`test_generator.py`) |
| Adapter: structured JSON logs | `adapters/jsonl.py` | Line form, array form, dotted-path field mapping, 13 tests |
| Adapter: OpenTelemetry traces | `adapters/otel.py` | `gen_ai.*` semantic conventions, attribute *and* span-event content shapes, status mapping, 17 tests |
| Adapter: direct database reads | `adapters/sqlsource.py` | DB-API 2.0 against stdlib sqlite3; batched `fetchmany`; connection closed even on early exit |
| Deduplicate | `core/fingerprint.py`, `store/` | Re-ingest of 5000 records stores 0; frozen digest vectors |
| Validate schema compliance | `core/validation.py` | Every rejection path named and counted, 31 tests |
| Write to the central log store | `store/postgres.py` | 4645 rows verified by SQL, not by the writer's own report |
| Configurable PII redaction before storage | `redaction/` | 11 default rules + TOML policy override + `Detector` protocol for NER, 43 tests |
| Sampling: uniform random | `core/sampling.py` | Spread across the population; segment proportions preserved |
| Sampling: stratified by feature/model/error-status | `core/sampling.py` | Largest-remainder allocation summing to exactly *n*; rare strata not rounded away |
| Sampling: signal-boosted | `core/sampling.py` | 3.2× the trouble yield of uniform on the same corpus |
| Sampling configurable per run | `core/sampling.py`, `cli.py` | `SamplingPlan`; `--mode/--size/--seed/--strata/--latency-percentile` |

## Verified against a real database

The repository contract runs against PostgreSQL 16 as well as the in-memory store — the
same test body, so the two cannot drift:

```bash
docker run -d --name evalmine-test-pg -e POSTGRES_PASSWORD=evalmine \
  -e POSTGRES_DB=evalmine -p 127.0.0.1:55433:5432 postgres:16
EVALMINE_TEST_POSTGRES_DSN="postgresql://postgres:evalmine@127.0.0.1:55433/evalmine" \
  uv run pytest tests/phase1 -q          # 351 passed
```

## Acceptance run

`bash scripts/acceptance_phase1.sh` — 5000 synthetic records, PostgreSQL 16, exit 0.
Every claim it prints it also checks; anything that does not hold exits non-zero.

### Ingest

```
ingest
  read        5000
  stored      4645
  duplicates   355
  rejected       0
  redacted     390 records, 390 hits, policy default/1

   ok   records read from both encodings (5000)
   ok   rows in the database match the report (4645)
   ok   read reconciles to stored + duplicates (5000)
   ok   corpus retained 4645 of 5000 records (92% distinct)
   ok   355 exact duplicates collapsed on the first ingest
```

3000 records were written as JSONL and 2000 as an OTLP trace file, so both adapters are
on the real path. The 355 first-pass duplicates are the deliberate share of byte-identical
greetings and one-word follow-ups the generator emits; without them, deduplication would
only ever be exercised by the re-run below.

### Deduplication, proven by counting rows

```
ingest
  read        5000
  stored         0
  duplicates  5000

   ok   records stored on the second run (0)
   ok   records seen as duplicates (5000)
   ok   rows after re-ingest (unchanged) (4645)
   ok   newest first_seen_at is unchanged by the re-run
```

The last line matters more than it looks. Corpus freshness — what share of the dataset
arrived recently — is measured from `first_seen_at`. A nightly re-run that refreshed it
would pin freshness at 100% forever and the metric would mean nothing.

### Redaction, proven against the database

The source files demonstrably contain PII:

```
source files contain: 69 emails, 71 card numbers, 74 IPs
   ok   sources carry PII for the redactor to remove
```

The database contains none of it:

```
   ok   rows containing an email address (0)
   ok   rows containing a card number (0)
   ok   rows containing an IP address (0)
   ok   390 rows carry redaction placeholders
   ok   rows with no redaction report (0)
```

The first check is not decoration. Without it, three zeroes would be equally consistent
with a redactor that works and with a corpus that never had any PII in it.

### Corpus

```
corpus
  records       4645
  synthetic     4645 (100.0%)
  redaction      390 hits
  window        2026-07-18 to 2026-07-31
  by feature
    meeting_notes                806  17.4%
    support_chat                 774  16.7%
    code_helper                  772  16.6%
    email_drafter                770  16.6%
    billing_assistant            766  16.5%
    doc_search_summary           757  16.3%
  by model
    qwen3.5:9b                  2309  49.7%
    gemma4:e4b                  1361  29.3%
    phi4-mini                    975  21.0%
  by status
    ok                          4492  96.7%
    error                         68   1.5%
    timeout                       50   1.1%
    content_filtered              35   0.8%
```

100% synthetic, stated by the data rather than by the README.

### Sampling

Same corpus (4645 records, 8.8% troubled), same seed, 200 records each:

| Mode | Troubled in sample | Non-`ok` statuses | Note |
|---|---|---|---|
| uniform | 17 / 200 (8.5%) | 6 | Matches the corpus, as it should |
| stratified | 46 / 200 (23.0%) | 34 | Equal weight per stratum lifts rare statuses |
| signal_boosted | 55 / 200 (27.5%) | 33 | **3.2× uniform** |

```
   ok   signal boosting yields 55 vs 17 uniform (>=3x)
   ok   uniform sample size (200)
   ok   stratified sample size (200)
   ok   signal_boosted sample size (200)
   stratified sample covers 52 distinct (feature, model, status) strata
```

Uniform landing on 8.5% against a corpus of 8.8% is the control: it confirms the other
two modes are doing something rather than the corpus being unusual.

A note on the boosted number, since 27.5% is lower than the weights alone suggest. The
"slow" signal boosts the top decile of latency, and most slow calls are otherwise
healthy — they are latency-regression candidates, not correctness ones. They consume
sample places without counting toward the trouble yield above. That is the sampler
working as specified, and the yield metric measuring only part of what it targets.

## Notable behaviour asserted

- **Identity is content, not provenance.** The same interaction read from JSONL and from
  an OTLP trace produces the same `log_id`. Timestamp, latency, session, and source path
  are excluded from the hash; all five change on re-export.
- **Fingerprint before redaction.** Two prompts differing only in their PII redact to
  byte-identical text. Hashing the redacted form would collide them and lose one.
- **Redaction is idempotent structurally**, not by luck: existing `[REDACTED:...]`
  placeholders are protected regions no candidate span may overlap, so the property holds
  whatever the rule set becomes.
- **Luhn, not just a regex.** `4111111111111111` is redacted; the 16-digit order number
  beside it is not.
- **No adapter raises.** Missing file, corrupt line, non-object line, broken SQL query,
  refused connection — each is a counted rejection and the run finishes.
- **Rejections carry no record text.** They land in reports and dashboards; echoing the
  record would put unredacted prompts into both.
- **Non-LLM spans are skipped silently.** A real trace file is mostly HTTP and database
  spans; reporting each as a rejection would bury the genuine failures.
- **Sampling is order-independent.** Reversing the input changes nothing, because each
  record's draw is keyed on its own id rather than its position.
- **`add_many` is all-or-nothing.** A partially applied batch leaves the caller unable to
  say which records landed, which makes a retry unsafe.

## Container stack

```bash
docker compose up --build
```

PostgreSQL publishes on `127.0.0.1` explicitly — a bare `5432:5432` listens on every
interface, and this store holds a normalized copy of production prompts. The `miner`
service runs the nightly job in miniature: generate, ingest, report.
