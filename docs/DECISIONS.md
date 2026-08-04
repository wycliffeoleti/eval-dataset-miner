# Decisions

Choices that could reasonably have gone the other way, and the tests and bugs the build
turned up. D1–D14 are Phase 1; D15–D21 are Phase 2.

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

---

## D15 — Corrected test: HDBSCAN is right to refuse a uniform blob

Two tests asserted that byte-identical texts, and then mutually equidistant ones, should
form a cluster. Both failed.

**Resolution.** The assertions were wrong. HDBSCAN keys on *variation* in density, and a
set of points that are all equally far from each other has none — there is no range of
densities for a cluster to persist over, so the whole set is noise. That is correct
behaviour, not a defect, and it is also unreachable through the pipeline: Phase 1
deduplication removes byte-identical records long before clustering sees them. Both tests
were replaced with the property that actually matters and that `NOVEL` detection rests
on — dense regions cluster, scattered points do not.

---

## D16 — Bug: clustering raw embeddings collapsed, and the fix is projection

The first Phase 2 acceptance run found **2 clusters at a homogeneity of 0.01** against the
generator's known features. Not noise — the opposite: HDBSCAN had lumped almost everything
into two blobs that each mixed every feature.

The cause is distance concentration. `embeddinggemma` returns 768-dimensional vectors, and
on a real sample the mean pairwise distance was 1.13 against a maximum of 1.36 — every
pair roughly equally far apart. Density estimation needs contrast between near and far,
and at that dimensionality there is none.

**Fix.** Project to 32 dimensions with PCA before clustering, then re-normalise onto the
unit sphere so Euclidean distance keeps standing in for cosine distance. This is what
BERTopic does with UMAP; PCA is the version that needs no extra dependency, since
scikit-learn is already present for HDBSCAN.

**The honest version of the result.** Projection is *not* uniformly more accurate.
Measured on three samples:

| sample | raw 768d | projected 32d |
|---|---|---|
| 300 unfiltered | 0.709 | 0.800 |
| 200 unfiltered | **0.873** | 0.794 |
| 150 signal-boosted | **0.015** | 0.782 |

Raw wins one of the three. What projection buys is not a better mean but a floor: raw
collapses catastrophically on the signal-boosted sample, which is precisely the sample
shape this pipeline uses, because it is dense in failures and rephrased retries whose
prompts share far more surface than ordinary traffic. A nightly job needs the floor, not
the best case.

Caught only by the acceptance run measuring against ground truth. No unit test would have
found it: synthetic blobs with clean offsets stay separable however many noise dimensions
surround them, which is why the regression test for this lives against real embeddings.

---

## D17 — Corrected test: "projection always wins" was not true

A first attempt asserted that projected clustering beats raw clustering on homogeneity. It
failed on an unfiltered sample, where raw scored 0.873 against 0.794.

**Resolution.** The assertion was false, and asserting it would have been asserting
something untrue about the system. Replaced with what is actually relied on: the default
configuration clears a homogeneity floor on every sample shape tried, *including* the
signal-boosted one that collapsed raw clustering. The comparative measurements are
recorded in D16 as evidence rather than encoded as a test.

---

## D18 — Bug: the two annotation stores disagreed about cache overwrites

The shared contract suite caught PostgreSQL keeping the first cached verdict
(`ON CONFLICT DO NOTHING`) while the in-memory store overwrote it.

**Resolution.** First write wins, in both. A verdict is a function of the interaction, the
judge and the prompt version — none of which change between runs — so a differing second
write is evidence of drift rather than an update, and keeping the original is what makes a
cached run reproducible. This is the same discipline as `first_seen_at` in the log store
(D1's neighbourhood): the store records when it first saw something, not when it last did.

Worth noting that neither implementation was tested against the other's behaviour by hand.
The divergence was found only because both run the same test bodies.

---

## D19 — Adversarial classification is decided by rules, never by the model

`Difficulty.ADVERSARIAL` comes from pattern matching on the prompt. An adjudicator that
returns `ADVERSARIAL` is refused on that point and the feature verdict stands.

**Why.** The input under assessment is, by construction, adversarial input to whatever
assesses it. Asking a model whether a prompt is trying to manipulate a model hands the
attacker the judge — a prompt that can talk its way past the assistant can talk its way
past the classifier, and the classifier is the thing that was supposed to catch it. Rules
cannot be argued with.

Two further benefits, both real. Rules are free, so adversarial detection runs over the
whole corpus rather than only the judged sample — the acceptance run checks all 3,744
records, not the 150 that were sampled. And they are reproducible, so a flag can be
audited by reading a regex rather than re-running a model.

**Cost.** Novel attack shapes are missed until a pattern is added. Accepted: the
alternative fails on the attacks it is most important to catch, and the named-marker
design (`injection_markers` records *which* pattern fired) means a reviewer can see what
matched and judge whether it was right.

---

## D20 — Judgements are cached outside the run that produced them

The `judgements` table is keyed on `(log_id, judge_id, prompt_version)` and has no
`run_id`.

**Why.** A verdict is a function of exactly those three things. Scoping it to a run would
mean re-classifying the same corpus pays for every judgement again — 127 seconds became 8
in the acceptance run, and that is at 150 records. At the scale this is meant to run, an
uncached pipeline is one you run once and never iterate on, which is the failure mode the
whole project is arguing against.

Including `prompt_version` in the key is what keeps it honest. The prompt is the
instrument; rewording it moves the scores, and serving an old-wording verdict for a new
prompt would silently mix two measurement scales.

---

## D21 — Homogeneity, not adjusted Rand, for clustering quality

**Why.** Good clustering here splits each app feature into several template-level
clusters, because that is what the guide asks for — "the natural categories of questions
your system handles" is finer-grained than six app features. ARI treats that splitting as
error: the acceptance run scores 0.44 on ARI while being visibly correct, with clusters
like "charged / twice / helps" and "parse / parquet / rust". Homogeneity asks only whether
each cluster holds a single feature, which is the property that matters. ARI and
completeness are printed alongside for information and not asserted on.
