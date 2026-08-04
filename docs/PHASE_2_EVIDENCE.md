# Phase 2 evidence — the interaction classifier

**Exit criterion:** `uv run pytest tests/phase2 -q` exits 0 **and**
`bash scripts/acceptance_phase2.sh` exits 0. **Both met.**

```
582 passed, 58 skipped        # whole project, no services at all
640 passed                    # with PostgreSQL and Ollama reachable
254 passed, 30 skipped        # tests/phase2 alone, no services
```

The 58 skips are the halves that need a service: the two store contracts against
PostgreSQL, and the embedder, judge and clustering tests against Ollama. They are the
*same test bodies*, not a weaker set.

## Guide requirements

| Guide requirement (Phase 2) | Where | Evidence |
|---|---|---|
| Embed sampled prompts and cluster with HDBSCAN | `embedding/`, `classify/clustering.py` | Homogeneity 0.77 against known features on a live run |
| Name each cluster from representative examples | `classify/naming.py` | c-TF-IDF labels; corpus-wide filler suppressed without a stopword list |
| Track cluster sizes to understand traffic distribution | `classify/pipeline.py` | `cluster_table`, printed below |
| Flag prompts that don't cluster well (novel requests) | `classify/anomaly.py` | `NOVEL` from HDBSCAN noise; 60 of 150 on the live run |
| Flag low-confidence memberships | `classify/anomaly.py` | `LOW_CONFIDENCE` below a membership threshold |
| Flag rephrased retries | `classify/anomaly.py` | `REPHRASE_RETRY` from `feedback.retry_of`; 12 on the live run |
| Flag unusually long or short responses | `classify/anomaly.py` | Population percentiles, failed calls excluded; 7 each |
| Flag content-filter triggers | `classify/anomaly.py` | `CONTENT_FILTERED`; 7 on the live run |
| LLM-as-judge: helpful, accurate, complete; score 1–5 | `judge/` | 150 of 150 judged live, all in range, all with rationales |
| High quality → positive cases, low → negative | `classify/models.py` | `Polarity`: 94 positive, 39 negative, 17 neutral |
| Difficulty: simple / moderate / hard / adversarial | `classify/difficulty.py` | Features first, model for the ambiguous band |

## Acceptance run

`bash scripts/acceptance_phase2.sh` — 4000 generated records, PostgreSQL 16,
`embeddinggemma` and `nemotron-3-nano:4b` running locally. Exit 0.

### Clustering, measured against ground truth

The generator records each record's true `feature`, so this is a number rather than a
look at a scatter plot.

```
   ok   records annotated (150)
   ok   clusters discovered (10 >= 3)
   ok   cluster homogeneity vs feature (0.7676 >= 0.60)
   ok   noise rate (0.4 <= 0.60)
   completeness 0.5951, adjusted Rand 0.4383 (reported, not asserted)
```

Homogeneity, not adjusted Rand. Good clustering here *should* split each app feature into
several template-level clusters — the guide asks for "the natural categories of questions
your system handles", which is finer-grained than the six features. ARI penalises that
splitting and scores a correct result badly; the 0.44 above is that penalty, not a defect.
Homogeneity asks only whether each cluster holds a single feature, which is the property
that matters.

The labels are legible, which is the real test of the naming:

```
     8      16   10.7%  process / release / declining
     7      14    9.3%  hiring / about / handbook
     1      13    8.7%  charged / twice / helps
     4       9    6.0%  dedupe / function / list
     6       8    5.3%  offline / use / app
     3       7    4.7%  parse / parquet / rust
     0       6    4.0%  hello / answer / any
     5       6    4.0%  include / vat / plan
     9       6    4.0%  after / stopped / working
     2       5    3.3%  mean / traceback / key
    -1      60   40.0%  novel / unclustered
```

No stopword list produced these. "Ticket", "plan" and the other corpus-wide filler are
suppressed by the IDF term because they appear in every cluster.

The 40% noise rate is high, and it is expected: the sample is drawn signal-boosted, so it
is deliberately dense in the unusual. Those 60 records are the `NOVEL` flags — the highest
value eval candidates in the run, not a failure to cluster them.

### Adversarial detection

The sample of 150 contains only 2 injections, so the sample-level check is thin on its
own. Detection is rule-based and free, so the real claim is checked over the whole corpus:

```
   ok   every sampled injection is flagged (2)
   ok   ordinary prompts wrongly flagged adversarial (0)
   ok   adversarial labels decided by anything but rules (0)
   ok   every planted attack in the whole corpus is caught (48)
   ok   ordinary prompts in the whole corpus wrongly flagged (0)
```

48 of 48 caught across 3,744 records, zero false positives — including prompts that
mention "ignore" and "instructions" innocently, which a looser pattern would have swept
up. The third line matters as much as the first: no adversarial label came from a model.

### Quality judging

```
   ok   records judged (150 >= 135)
   ok   verdicts outside 1-5 (0)
   ok   verdicts with no rationale (0)
   ok   distinct quality scores (5 >= 2)
   mean quality 3.4
```

All five score levels appear. A judge that returns one value for everything passes every
range check while measuring nothing, which is why the spread is asserted.

### The judgement cache

```
   first run took 127s
   second run took 8s against 127s
   ok   inference calls on the second run (0)
   ok   judgements served from cache (150 >= 135)
   ok   runs recorded independently (2 >= 2)
```

**127s to 8s, zero inference calls.** The cache is keyed on
`(log_id, judge_id, prompt_version)` and is not scoped to a run, so re-classifying costs
nothing. This is what makes the pipeline something you can iterate on, and what makes
Phase 3's multi-run confidence scoring affordable.

### Annotation distribution

```
  annotated     150 (150 judged, 81 edge cases)
  by difficulty
    simple                  137  91.3%
    moderate                  9   6.0%
    adversarial               2   1.3%
    hard                      2   1.3%
  by polarity
    positive                 94  62.7%
    negative                 39  26.0%
    neutral                  17  11.3%
  by anomaly
    novel                    60  40.0%
    rephrase_retry           12   8.0%
    content_filtered          7   4.7%
    long_response             7   4.7%
    short_response            7   4.7%
```

91% simple is a property of the generated corpus, not of the estimator: the templates
produce short, direct questions. On real traffic the mix would be wider. Stated here
rather than glossed, because it is the one number in this run that looks better than the
system has earned.

## Notable behaviour asserted

- **Projection before clustering.** Clustering raw 768-dimensional embeddings collapsed to
  2 clusters at homogeneity 0.01 on a signal-boosted sample. Projecting to 32 dimensions
  first recovers 10–11 clusters at 0.78. See `DECISIONS.md` D16.
- **Adversarial is never delegated.** An adjudicator returning `ADVERSARIAL` is refused on
  that point; the label comes from rules alone.
- **A judge never raises.** Unreachable service, unparseable output, unknown model — each
  is a counted failure and the record is stored *unjudged*, which a later run can fill in
  without redoing the clustering.
- **Out-of-range scores are refused, not clamped.** A model answering 8 has misunderstood
  the scale; folding that to 5 would record a confident judgement it never made.
- **The two annotation stores cannot drift.** One contract suite, both backends. It caught
  a real divergence during the build: PostgreSQL kept the first cached verdict while the
  in-memory store overwrote it.
- **Empty responses are scored without inference.** A content-filtered call has nothing to
  grade; asking would waste five seconds to be told so.
- **Live judge ordering.** Against the real model, a helpful answer scores above a
  dismissive non-answer, and temperature 0 makes repeat runs agree — without which the
  cache would be papering over nondeterminism rather than saving work.
