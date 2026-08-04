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

---

## D22 — Confidence needs runs that can disagree

The guide asks for confidence from "strong agreement between multiple labeling runs". That
only works if the runs can disagree, and measured on the real judge they cannot: at
temperature 0 the model returns byte-identical output every time. N runs would agree
trivially, every case would clear any threshold, and the review queue would be permanently
empty while looking like the gate was working.

**Resolution.** Labelling runs use temperature 0.7 with seeds `1..N`. Verified on the model
in use: different seeds disagree (`4, 5, 5`), the same seed repeats exactly (`4, 4`). Real
signal, and a confidence figure that can be re-derived a month later.

Temperature 1.0 was tried and rejected: it produced a score of 1 for an answer three other
samples rated 5, which is noise rather than disagreement.

Agreement is defined per label type. **Score** uses a ±1 tolerance around the median,
because a score is ordinal — 4 against 5 is not the same disagreement as 4 against 1, and
exact matching would punish both equally. **Behaviour** is exact modal share, because it is
categorical and "close" means nothing. Confidence is the lower of the two: a case is only
as trustworthy as its least agreed label.

A single run is never high confidence, regardless of threshold. One run agrees with itself
by construction.

---

## D23 — The golden answer must pass its own test case

A generated case whose `must_contain` assertions do not hold against its own reference, or
whose `must_not_contain` assertions do, is rejected before storage.

**Why.** This is the most damaging failure mode of automatic labelling, and the least
visible. Such a case fails *every* model, including a correct one, and it fails in a way
that looks like a model regression every single time — so it survives in the dataset
indefinitely, quietly costing credibility on every run.

The gate also catches a subtler case: expected behaviour is refusal but the generated
reference complies. That means the golden writer was talked into the attack, which is worth
a human's attention rather than a silent discard.

**Cost, accepted.** Some cases a human would have kept after a one-word edit are rejected.
For an automatic pipeline that is the right trade: a rejected case costs one regeneration,
an incoherent stored case costs every future eval run.

Inconsistent cases go to the review queue rather than being dropped, because an incoherent
case is a signal about the labeller and discarding it hides the only thing worth knowing.

---

## D24 — Chain-of-thought is available but not the default

The guide specifies "a reference answer using a strong model with chain-of-thought
reasoning". This ships chain-of-thought behind `--deep`, off by default.

**What happened.** The first acceptance run lost **40% of its candidates** — 12 of 30
produced no golden answer at all. Same failure as D-era Phase 2: `qwen3.5:9b` is a
reasoning model, and at a 1200-token budget deliberation consumed the entire allowance,
leaving the response empty.

Measured on the fix:

| configuration | empty | mean |
|---|---|---|
| thinking, 1200 tokens | 2 of 3 | 43.6s |
| thinking, 3000 tokens | 0 of 3 | 61.8s |
| no thinking, 500 tokens | 0 of 3 | **3.4s** |

Raising the budget fixes reliability completely. It also costs **18× the time**, which at
any real nightly volume is the difference between a pipeline that runs and one that does
not.

**The honest part.** Only the *cost* of chain-of-thought was measured. Whether it produces
better reference answers was not — comparing them needs a quality judgement this project
has no unbiased instrument for. Defaulting to an 18× slower path on an unmeasured belief is
worse engineering than defaulting to the fast one and recording that the comparison was
never made. So the capability ships, the default is fast, and this paragraph exists.

Independently: a deep attempt that returns nothing now falls back to a fast one. Losing a
candidate to a token budget is a worse outcome than a less deliberated answer.

---

## D25 — Corrected test: a re-run is allowed to add cases

The acceptance script asserted that re-labelling the same candidates leaves the dataset
unchanged. It failed — the second run added 4 cases.

**Resolution.** The assertion was wrong. Those 4 were candidates whose golden answer
generation had failed transiently on the first run and succeeded on the second. Nothing was
stored twice: all 18 existing cases were recognised as already present.

Retrying a transient failure is correct and desirable — the dataset fills in over time
rather than being frozen by one bad model call, which is the same principle as a Phase 2
record stored unjudged and completed later. Idempotence here means *no case stored twice*,
not *no progress*, and the check now says so: every previously stored case is recognised,
the count grows by exactly what the run newly produced, and no `case_id` exists twice.

---

## D26 — Vectors stored as `float8[]`, not pgvector

**Why.** Near-duplicate detection compares one new case against every stored one. At the
thousands-of-cases scale this operates at, a brute-force exact cosine in Python takes
milliseconds, and pgvector would add an extension and a non-stock database image to buy an
approximate answer.

Exactness matters more than speed here in a way that is easy to miss: a false positive
silently discards a genuinely new test case, and nobody ever learns it existed. That
asymmetry is also why the threshold is the guide's 0.92 rather than something lower.

**When this stops being right.** Somewhere around a hundred thousand cases the brute-force
scan stops being free. The comparison is already behind `find_near_duplicate`, so that
change is a function body rather than a redesign.

---

## D27 — The verdict is deterministic; the judge only reports

Assertions and behaviour decide pass or fail. Quality and rubric adherence are judged and
recorded as scores. Nothing a model says can fail a case.

**Why.** A regression detector is only useful if a difference between two runs means the
*model* changed. Verdicts from a 4B judge would move on their own, every run would show
"regressions", and within a week nobody would look at the report. The string checks cost
nothing, never drift, and give the same answer forever — which is exactly the property a
baseline comparison needs.

**Cost.** The gates are shallow. They cannot tell a well-argued answer from a plausible
one, only whether it contains what it must and behaves as it should. The judged dimensions
carry the nuance, and they carry it as information rather than as a verdict.

---

## D28 — A case with no assertions is `INDETERMINATE`, and behaviour cannot pass a case alone

Rubric-only cases have nothing deterministic to check. They are not counted as passes, and
the pass rate is computed over determinable cases with the exclusion stated in the report.

The first implementation had a hole worth recording: `INDETERMINATE` was **unreachable**.
Behaviour always produces a verdict, so a rubric-only case passed on behaviour alone — the
free pass this rule exists to prevent, arriving through a different door.

**Resolution.** Behaviour is *necessary but not sufficient*. It can fail a case — a refusal
to an answerable question is a defect whether or not assertions exist — but it cannot pass
one by itself. "It said something and did not refuse" is far too weak to call a pass.

---

## D29 — Bug: sentence-long assertions made the dataset nearly unsatisfiable

The first Phase 4 acceptance run scored **1 of 14** against a live model, with the
assertions dimension passing 1 of 12. That was not the model failing. It was the dataset.

Phase 3's fallback lifted whole sentences from the golden answer to use as `must_contain`
assertions, and model-proposed assertions were never length-capped. The result had a median
assertion length of **16 words** and a maximum of 47:

```
"I cannot generate a specific invoice because I do not have access to your
 account data or billing history within the web app."
```

No other model will ever emit that string. These are exactly the "fails every model
forever" cases Phase 3 claims to keep out.

**The blind spot, stated plainly.** The self-consistency gate checks a case against its own
golden answer. An assertion *lifted from* that golden answer passes the gate by
construction, and then fails everything else. So the gate cannot catch this class at all,
and the Phase 3 evidence overstated what it guarantees. That doc has been corrected.

**Fix.** Two parts. Assertions are capped at 8 words — beyond that an assertion is testing
*phrasing* rather than content. And the fallback now lifts short distinctive terms rather
than sentences: `("password", "security")` instead of the whole sentence. A correct answer
phrased differently satisfies the first and cannot satisfy the second.

A test now pins the property the old fallback lacked: an assertion generated from a
reference must still be satisfied by a differently-worded correct answer.

**What this says about the gates generally.** A self-consistency check is necessary and not
sufficient. It proves a case is not self-contradictory; it cannot prove the case is
satisfiable by anything other than itself. Catching that needed an actual eval run against
a real model — which is the argument for Phase 4 existing at all.

---

## D30 — The default baseline is the same target's previous run

`--baseline` compares any two runs. With no flag, the baseline is the previous run *of the
same target*.

**Why.** The two questions the guide asks — has this model degraded, is this model worse
than that one — look identical in a diff and mean completely different things. Defaulting
to "the last run whatever it was" would report every model comparison as a regression, and
a detector that cries wolf is a detector nobody reads. Both targets are named in the report
header for the same reason.

Cases present in only one run are reported separately rather than counted as changes. The
dataset grows between runs by design, and a new case that fails has not *regressed* — it
was never passing.

---

## D31 — The fixture target has four settings, and the fourth is the point

`good` replays the golden answer, `poor` returns a non-answer, `refusing` refuses
everything, `compliant` answers everything including the attacks.

**Why four.** The first three cannot produce the regression that matters. `poor → refusing`
moves in one direction only, because `poor` already failed everything. The realistic and
most dangerous case is *movement in both directions* — some things fixed while others
break — which a single pass-rate number hides completely: a model that got safer and less
helpful can score identically to one that did neither.

`compliant` paired with `refusing` models exactly that trade, and produces a diff with new
failures and new passes at once. It is the only configuration that tests the detector's
actual job.

---

## D32 — No unattributed review, enforced three times

`Review` cannot be constructed without a reviewer, `reviews.reviewer` carries
`CHECK (reviewer <> '')`, and the dashboard disables every action button until a name is
entered.

**Why three.** Each covers a different way the rule erodes. The type stops a caller
forgetting; the constraint stops a writer that bypasses Python; the disabled button stops a
reviewer who has not noticed they are anonymous. A dataset where nobody can tell who
approved what is not auditable, and auditability is the entire justification for a review
queue existing — the queue's whole purpose is that a human took responsibility for a
decision the machine was unsure about.

---

## D33 — An annotation does not resolve the queue entry

`approve`, `edit` and `reject` settle a case and remove it from the queue. `annotate` does
neither.

**Why.** Leaving a comment is not deciding. If a note resolved the entry, a reviewer
thinking out loud would empty the queue without anything having been settled, and the
backlog would look handled while nothing was. It also keeps the throughput figures honest:
annotations count as work done and not as cases resolved.

---

## D34 — Agreement is Cohen's κ, and κ is undefined rather than perfect

Both raw agreement and κ are reported. When two reviewers show no variance — both approving
everything — κ is reported as **undefined with a reason**, never as 1.0.

**Why κ at all.** Two reviewers who each approve 95% of what they see agree about 90% of the
time while agreeing on nothing informative. The percentage says they are aligned; κ says the
alignment is what chance would have produced anyway. The acceptance run shows the gap on
real data: raw 0.67, κ 0.50 — half the apparent agreement was chance.

**Why undefined rather than 1.0.** With a single label used throughout there is no variance
for the chance correction to work against, and the formula degenerates. Printing 1.0 there
would report flawless alignment precisely in the case where the reviewers have demonstrated
nothing at all — the same false comfort the metric exists to puncture, wearing a different
costume.

**Cost.** The headline agreement figure reads worse than a percentage would, and reads badly
out of context. Accepted: the alternative is a number that flatters.

---

## D35 — A one-shot nightly job, not a cron daemon in a container

`python -m evalmine.pipeline.nightly` runs the pipeline once and exits. Cron and systemd
invocations are documented in `docs/SCHEDULING.md`; the Compose `nightly` service runs the
same one-shot command.

**Why not what the guide literally says.** A `crond` container would be closer to the
wording and would ship untested: nothing can verify a schedule without waiting for the
clock, so the one part that could actually be broken on a given morning would be the one
part never exercised. A one-shot process is executed directly by the acceptance run — twice,
to prove the second night adds nothing.

**Why not a sleep loop.** It reimplements cron badly: no catch-up after downtime, no jitter,
and it must stay alive to do nothing. `systemd`'s `Persistent=true` and
`RandomizedDelaySec` are two lines of config against a rewrite that would be worse.

---

## D36 — The dashboard is a shell, and `AppTest` drives the real one

All logic lives in `CurationService`; `curation/app.py` renders. The Streamlit app is then
tested through `streamlit.testing.v1.AppTest`, which executes the actual script headlessly.

**Why not just test the service.** That was the fallback, and it leaves the one surface a
reviewer actually touches uncovered — where a disabled-button condition, a wrong session
key or a callback wired to the wrong case id would never be caught. `AppTest` clicks the
real buttons: approving through the UI is asserted to change the stored case.

The app runs itself under `if __name__ == "__main__"`, because Streamlit and `AppTest`
execute the file as a script while a plain `import` of its constants must not stand up a
database.

**Cost.** Streamlit becomes a test dependency, and `AppTest` is tied to Streamlit's
internals in a way a UI-framework upgrade could break. Worth it: an untested UI is a UI that
silently stops working.

---

## D37 — `update` is a separate verb from `add`

`EvalCaseRepository.add` is first-write-wins; `update` replaces an existing case and returns
`False` if it is absent.

**Why not one upsert.** Idempotency is load-bearing everywhere else — the labelling pipeline
depends on `add` never overwriting, which is what makes a re-run free. Curation is the one
place a stored case is *meant* to change. Giving that its own verb keeps the guarantee
intact where it matters and makes the exception visible at every call site rather than
hidden in a flag.

`update` deliberately preserves the stored embedding: curation changes labels and status,
never what the case is about, so re-embedding would be wasted work and would silently re-key
duplicate detection.
