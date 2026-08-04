# Decisions

Choices that could reasonably have gone the other way, and the two tests plus two bugs
the build turned up.

---

## D1 — Identity is the content, excluding everything incidental

`log_id` is a SHA-256 over `(feature, model, system_prompt, user_prompt, response_text)`
and nothing else. Timestamp, latency, token counts, session id, and source path are
deliberately excluded.

**Why.** All five change every time a log is re-exported. If any entered the hash, a
nightly re-ingest over unchanged files would duplicate the entire corpus every night, and
the store would grow without the dataset growing.

**Cost.** Two genuinely different calls with identical text and model collapse to one
record. That is the intended reading of "the same interaction", but it means the store
counts *distinct interactions*, not API calls. Anything that needs call volume has to
measure it upstream.

Fields are length-prefixed before hashing (`5:hello` rather than `hello|`) so content
cannot shift across a field boundary and collide — `feature="ab", model="c"` must not
hash the same as `feature="a", model="bc"`. Tested directly.

---

## D2 — The fingerprint is taken before redaction, not after

**Why.** Two decisive reasons. First, if the policy changes between runs the redacted
text changes, so hashing it would re-key the whole corpus and a re-ingest would duplicate
everything. Second and worse: "my address is alice@example.com" and "my address is
bob@example.com" redact to *byte-identical* text. Hashing the redacted form would collide
them and silently drop one — a data-loss bug that leaves no trace.

**Cost.** `log_id` cannot be recomputed from the stored row, because the store never sees
the text it was derived from. Mitigated by storing `redaction.policy_id` on every row, so
it is always knowable which policy produced the stored text.

---

## D3 — Redaction status is tri-state, and the store enforces it

`InteractionLog.redaction` is `None` until the redactor has run, and a report with zero
hits is a *different value* from no report. `LogRepository.add` refuses `None`, and
`migrations/001_logs.sql` declares `redaction JSONB NOT NULL`.

**Why.** If a clean record and an unprocessed one were indistinguishable, the store's
refusal would be unenforceable — there would be no way to tell them apart. Restating the
rule in SQL means a writer that bypasses the Python layer still cannot insert unredacted
text.

Considered and rejected: a boolean `redacted` flag. It carries no policy id, so a corpus
redacted under three different policies over its lifetime would be indistinguishable from
one redacted under a single policy.

---

## D4 — `synthetic` has no default

**Why.** The portfolio narrative for this project says "simulated production traffic".
That claim is only honest if the flag is impossible to omit by accident, and a default —
either default — makes omission silent. A record that declares itself synthetic also
wins over the ingest run's declaration, so a generator's own output cannot be laundered
into looking real by a misconfigured run.

---

## D5 — Conservative phone matching, and a Luhn check on cards

The phone rule requires a leading `+` country code. The credit-card rule runs a Luhn
checksum on top of the regex.

**Why.** A pattern loose enough to catch local phone numbers also eats order numbers,
version strings, and timestamps. A redactor that mangles ordinary text destroys the eval
corpus it exists to protect, and the damage is invisible until someone reads a test case
and finds it incoherent. False negatives here are recoverable — the `Detector` protocol
takes an NER model later. False positives are not: the original text is gone.

The acceptance run demonstrates the distinction: `4111111111111111` is redacted, and the
16-digit order number next to it is not.

---

## D6 — Bug: the percentile threshold used `>=` and marked everything slow

`signal_score` compared `latency_ms >= slow_above_ms`. In the first acceptance corpus,
95% of records shared the p90 latency value, so *every* record scored as slow — which
flattened the weights and reduced signal-boosted sampling to barely better than uniform
(36 troubled per 120 against uniform's 30).

**Fix.** Strictly greater. A percentile threshold on a tie-heavy distribution has to be
strict, or the entire mass sitting at the percentile is swept in. Real latency
distributions are full of ties around round numbers, so this is the normal case rather
than a pathological one.

Caught by an acceptance check comparing boosted yield against uniform on the same corpus.
No unit test would have found it: every unit test used a synthetic latency spread with no
ties.

---

## D7 — Corrected test: `luhn_ok` conflated the checksum with card length

The first implementation rejected anything outside 13–19 digits, so it failed on
`79927398713` — the classic Luhn test vector.

**Resolution.** The function is named `luhn_ok`; it should compute the Luhn checksum and
nothing else. Card-length bounds are the *rule's* business and the default pattern
already expresses them (`{12,18}\d`), so behaviour is unchanged and the function now does
one thing. The test kept the classic vector.

---

## D8 — Corrected test: OTLP integers arrive as strings, and should

`test_a_gen_ai_span_becomes_a_complete_record` asserted `prompt_tokens == 41`. The adapter
yields `"41"`, because OTLP/JSON encodes 64-bit integers as strings to survive
JavaScript's number precision.

**Resolution.** The assertion was wrong, not the adapter. Coercing numbers inside the
adapter would put type coercion in three places — one per adapter — which is exactly the
drift `core/validation.py` exists to prevent. The assertion now documents the contract,
and the adjacent test proves the value reaches `41` through validation.

---

## D9 — Corrected test: a stratum's quota can never exceed its size

A test asserted that a stratum smaller than its proportional quota "gives up its surplus".
It failed, and the reason is that the situation cannot arise: with
`quota = total × size ÷ population` and `total ≤ population`, a quota is always at most
the stratum's size.

**Resolution.** The test encoded an intuition the allocator was right to contradict. It
was rewritten to cover the path that *is* reachable — the per-stratum floor of 1 pushing
the initial allocation past the requested total, forcing places to be handed back. The
defensive `min(quota, size)` clamp stays; it costs nothing and documents the bound.

---

## D10 — Bug: the generator's prompt space was too small and the corpus collapsed

The first acceptance run stored 1074 rows from 5000 generated records. The template space
was a few hundred distinct prompts, so thousands of records fingerprinted identically and
deduplication removed 79% of them.

Worse than the count: deduplication *flattened the distribution*. A category seen 500
times and one seen once both collapse to a single row, so the stored corpus showed 20.6%
failures against a configured 7.5% — rare categories wildly over-represented relative to
the traffic that produced them.

**Fix.** Real users attach specifics — a ticket number, a date, which plan they are on —
so prompts now carry a detail clause drawn from a large space. 92% of generated records
now survive as distinct, and a deliberate 4% share of byte-identical greetings remains so
deduplication is still exercised on a *first* ingest and not only on a re-run.

The production failure rates were lowered at the same time (7.5% → 3.8% failures, ~13%
→ 8.8% troubled overall). A corpus where 40% of calls went wrong leaves signal-boosted
sampling nothing to lift: uniform would already return mostly trouble, and the mode would
look like decoration rather than a mechanism.

Both properties are now pinned by tests (`TestDistinctness`) and by an acceptance check,
so a future template change cannot regress them silently.

---

## D11 — In-memory store holds serialised rows, not objects

**Why.** If the in-memory store held `InteractionLog` objects directly it would never
exercise the serialisation path, and the shared contract suite would pass for it while
PostgreSQL failed on an encoding bug. Round-tripping through the same `to_row`/`from_row`
helpers means a serialisation defect fails the suite with no database running.

**Cost.** The in-memory store is slower than it needs to be. Irrelevant at test sizes.

---

## D12 — Sampling draws are keyed on record identity, not drawn from a stream

Instead of `random.Random(seed).sample(population, k)`, each record gets
`sha256(f"{seed}:{tag}:{log_id}")` mapped into `[0, 1)`, and the sampler takes the
extreme keys.

**Why.** A stream-drawn sample depends on iteration order, so the same seed over the same
records would return different samples depending on how the store happened to order its
rows — or on whether a filter ran first. Keying on identity makes a sampling run
reproducible from the seed alone, which is what lets a number in a report be checked a
month later.

Signal-boosted mode uses Efraimidis–Spirakis (`key = u^(1/weight)`, take the largest),
which is exact weighted sampling without replacement and composes with identity keying.

---

## D13 — The base weight for a healthy interaction is non-zero

`SignalWeights.base = 1.0` rather than 0.

**Why.** A boosted sample that can never select a healthy interaction produces an eval
set made entirely of known failures. Such a set can detect that a failure was *fixed*,
but it can never detect a *regression* — there is no passing case in it to break. The
acceptance run confirms healthy records still make up the majority of a boosted sample.

---

## D14 — Zero runtime dependencies

The ingestion layer is standard library only. `psycopg` is an optional extra, because
PostgreSQL is a service rather than a library.

**Why.** The whole Phase 1 test suite runs with nothing installed but pytest, which keeps
the feedback loop fast and makes the project reviewable by someone who does not want to
build an environment first. Nothing in scope — hashing, regexes, TOML, percentiles,
weighted sampling — needs a third-party package.

**Revisited in Phase 2**, which needs an embedding model, HDBSCAN, and a judge. Those are
real dependencies for real work, not conveniences.
