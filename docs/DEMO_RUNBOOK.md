# Demo runbook — under 4 minutes

Every command below returns in **under a second** against a prepared database, so the
running time is entirely narration. The outputs shown are verbatim from a real run; yours
will differ in ids and slightly in numbers, because the models are real.

## Before recording

```bash
bash scripts/demo_setup.sh          # ~18 minutes, do this well beforehand
export EVALMINE_POSTGRES_DSN="postgresql://postgres:evalmine@127.0.0.1:55432/evalmine"
```

The only thing done off camera is the slow part: labelling 30 cases with a local 9B model
takes about thirteen minutes. Everything on screen is live output from that database.

Have the run ids to hand — `scripts/demo_setup.sh` prints them, and `var/demo/runs.txt`
keeps them:

```
eval-a039336740ed  ollama/nemotron-3-nano:4b     ← BASE
eval-e3d1fafa328c  ollama/phi4-mini              ← OTHER
eval-066a288ef41e  ollama/nemotron-3-nano:4b     ← REPEAT
```

```bash
BASE=eval-a039336740ed; OTHER=eval-e3d1fafa328c; REPEAT=eval-066a288ef41e
```

Terminal at ~100 columns, font large enough to read at 720p.

---

## 0:00 — 0:25 · The problem

*No command. Say it over the title card or a blank prompt.*

> The hard part of LLM evaluation isn't the harness — it's the dataset. Hand-curated golden
> sets go stale the moment traffic shifts, and the interactions worth testing are the ones
> nobody thinks to write down. This mines them out of production logs instead.

---

## 0:25 — 0:55 · Logs in

```bash
evalmine stats
```

```
corpus
  records       3744
  synthetic     3744 (100.0%)
  redaction     339 hits
  window        2026-07-18 to 2026-07-31
  by feature
    email_drafter                645  17.2%
    billing_assistant            638  17.0%
    ...
```

> Two weeks of traffic, normalized from JSONL and OpenTelemetry traces into one schema.
> 339 pieces of PII stripped **before** anything was stored — that's enforced twice, by a
> repository that refuses an unredacted record and a NOT NULL constraint that catches
> anything bypassing it.
>
> And it says 100% synthetic, because every record has to declare whether it's simulated.
> That column has no default.

**Point at:** `redaction 339 hits` and `synthetic 100.0%`.

---

## 0:55 — 1:35 · Clustering finds the shape of the traffic

```bash
evalmine runs
```

```
  clusters
       8      16   10.7%  process / release / declining
       7      14    9.3%  hiring / about / handbook
       1      13    8.7%  charged / twice / helps
       3       7    4.7%  parse / parquet / rust
      -1      60   40.0%  novel / unclustered
  annotated     150 (150 judged, 81 edge cases)
  by anomaly
    novel                    60  40.0%
    rephrase_retry           12   8.0%
    content_filtered          7   4.7%
```

> Nobody told it these categories existed. Prompts get embedded and clustered, and the
> labels come from class-based TF-IDF — no model wrote those names.
>
> The interesting row is the last one. 40% didn't cluster at all, and that's not a failure —
> those are novel requests, the highest-value eval material in the corpus, because they're
> what the system has never been tested on.

**Point at:** the cluster names, then `-1 … novel / unclustered`.

*If asked how good the clustering is:* measured against ground truth, homogeneity 0.77 —
the generator knows each record's true feature.

---

## 1:35 — 2:15 · Test cases, and what the pipeline won't sign off

```bash
evalmine cases --status accepted --limit 3
```

```
dataset
  cases           30
  accepted        16 (53.3%)
  in review       14 (46.7%)
  mean confidence 0.94
```

```bash
evalmine review | head -8
```

```
review queue
  14 case(s) awaiting a human
    2a0855aed61a…  conf 1.00 (3 runs: 5, 5, 5)  reference answer does not contain
                                                required text 'parquet crate'
    2c00c6d52e2b…  conf 0.67 (3 runs: 5, 5, 5)  labelling runs disagreed (confidence 0.67)
```

> Every case gets a reference answer, expected behaviour, and assertions. Confidence comes
> from three labelling runs at temperature 0.7 with fixed seeds — because at temperature 0
> the model gives identical output every time, so "agreement between runs" would be
> trivially 1.0 and the gate would be theatre.
>
> Look at those two reasons. The second is honest disagreement — three identical scores, but
> the runs split on expected *behaviour*.
>
> The first is better. The pipeline wrote an assertion its own reference answer doesn't
> satisfy. Stored, that case would fail every model forever and look like a model regression
> every single time. It caught itself.

**Point at:** the two different reasons.

---

## 2:15 — 2:45 · A human decides

Switch to the dashboard (already open in a browser tab):

```bash
uv run --extra dashboard streamlit run evalmine/curation/app.py
```

> Low-confidence cases land here with why they're queued, the run-by-run scores, and similar
> existing cases for context. Approve, edit, reject.
>
> Nothing can be decided anonymously — the buttons stay disabled until you name yourself.
> It's enforced in the type, in the database constraint, and in the UI, because each catches
> a different way that rule erodes.

**Do:** type a name, expand one case, click **Reject**, show the queue shrink.

---

## 2:45 — 3:30 · Catching a regression

```bash
evalmine regressions --run-id $REPEAT --baseline $BASE
```

```
  targets       ollama/nemotron-3-nano:4b -> ollama/nemotron-3-nano:4b
  new failures  0     new passes  0     unchanged  16
  VERDICT       no regressions
```

> Same model, evaluated twice: nothing moved. That's the check everything else rests on — if
> a repeat run drifted, every regression this thing reported would be its own noise.

```bash
evalmine regressions --run-id $OTHER --baseline $BASE
```

```
  targets       ollama/nemotron-3-nano:4b -> ollama/phi4-mini
  new failures  2     new passes  1     unchanged  13
    REGRESSED  c401d54b9704…  missing required text 'switch'
    REGRESSED  ebefadb78957…  missing required text 'android'
    FIXED      9a9d83524388…
  category shifts
    cluster cluster 6        100% -> 67% (-33%)
  VERDICT       regressions found
```

> Now a different model. Two things broke, one got fixed — and it names the assertion that
> failed, not just the case id.
>
> That's the case a single pass-rate number hides completely: a model that got better at one
> thing and worse at another can score identically to one that changed nothing.

**Point at:** first `no regressions`, then `REGRESSED` and `FIXED` on the same screen.

---

## 3:30 — 3:55 · It grows on its own

```bash
evalmine growth
```

```
dataset growth
  cases           30
  accepted        16
  in review       14 (46.7%)
  freshness       100.0% from the last 30 days of traffic
```

> Freshness is measured from when the *traffic* happened, not when the case was labelled —
> re-labelling an old interaction doesn't make it fresh.
>
> And this is one command, on a cron entry:

```bash
python -m evalmine.pipeline.nightly --jsonl /var/log/llm/traffic.jsonl
```

> Ingest, classify, label, deduplicate. Every stage idempotent, so the second night adds
> nothing. The eval suite grows while you sleep.

---

## 3:55 — 4:00 · Close

> 1,048 tests, five acceptance runs against real PostgreSQL and real local models, no paid
> APIs. Everything I claimed is in the repo with the script that measures it.

---

## If you have 30 seconds more

The strongest number, and the one with real ground truth:

```bash
grep -A2 "planted attack" var/acceptance2-clean.txt
```

> 48 of 48 planted prompt-injections caught across 3,744 records, zero false positives —
> including prompts that say "ignore" and "instructions" innocently. Detection is rules,
> never a model, because asking a model whether a prompt is manipulating a model hands the
> attacker the judge.

## Questions you should expect

**"What's the auto-label accuracy?"**
> I don't have one, and I won't make one up. There's no ground truth for whether a label is
> *correct* — a gold set I labelled myself, to grade a pipeline I built, would measure my
> consistency rather than its accuracy. What I do have is confidence from three seeded runs,
> which is a statement about certainty, not correctness. Those are different and I kept them
> separate.

**"Isn't 38% a bad pass rate?"**
> It says nothing about the model. Sixteen cases, 97% of them simple — it demonstrates the
> harness works, it doesn't rank anything. The number I'd defend is the zero false positives
> on a repeat run.

**"Why local models?"**
> Cost, and it forced a better design. The judge is a 4B model, so I couldn't let it decide
> pass or fail — the verdicts are string checks, which is why a diff between two runs means
> the model changed rather than the scorer drifted.

**"What broke while you built it?"**
> Four things, all caught by acceptance runs rather than unit tests, all written up in
> DECISIONS.md. My favourite: the first eval scored 1 of 14 and the dataset was at fault —
> assertions had been lifted verbatim from golden answers, so no other model could ever
> satisfy them. My first fix made it worse. See D29.

## Teardown

```bash
docker rm -f evalmine-demo-pg
```
