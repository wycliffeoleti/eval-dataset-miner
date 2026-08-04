# Phase 3 evidence — the auto-labeling pipeline

**Exit criterion:** `uv run pytest tests/phase3 -q` exits 0 **and**
`bash scripts/acceptance_phase3.sh` exits 0. **Both met.**

```
767 passed, 82 skipped        # whole project, no services at all
849 passed                    # with PostgreSQL and Ollama reachable
185 passed, 24 skipped        # tests/phase3 alone, no services
```

## Guide requirements

| Guide requirement (Phase 3) | Where | Evidence |
|---|---|---|
| Generate a reference answer with a strong model and chain-of-thought | `labeling/golden.py` | `qwen3.5:9b`; CoT behind `--deep`, see D24 for why it is not the default |
| Verify factual answers against source data if available | `Golden.source_verified` | Seam only. There is no knowledge base here, so it stays `None`; the acceptance run asserts **zero** cases claim otherwise |
| Generate a quality rubric for subjective questions instead | `labeling/golden.py` | 12 of 30 cases are rubric-based |
| Store both the reference and the rubric | `Golden` | Both fields; a case with neither is refused at construction |
| Label: expected quality score 1–5 | `LabelSet` | Median across the N runs |
| Label: expected behaviour (answer / refuse / clarify) | `ExpectedBehaviour` | 27 answer, 3 clarify in the live run |
| Label: key assertions the response must contain | `Assertion` | Only phrases every run proposed; 22 cases carry assertions |
| Label: assertions the response must NOT contain | `Assertion` | Validated against the reference — three incoherent ones caught below |
| Label: difficulty and category from the classifier | `EvalCase` | Carried from the Phase 2 annotation |
| Confidence from agreement between multiple labelling runs | `Confidence` | 3 seeded runs at temperature 0.7; see D22 |
| High confidence → dataset, low → human review queue | `labeling/pipeline.py` | 16 accepted, 14 queued |
| Deduplicate against existing eval data at cosine > 0.92 | `labeling/dedup.py` | A restated prompt is flagged; threshold is the guide's |
| Track which clusters are well represented and which are sparse | `labeling/coverage.py` | Deficit-ordered table below |
| Prioritise generation for under-represented categories | `coverage()` | The ordering *is* the priority |

## Acceptance run

`bash scripts/acceptance_phase3.sh` — 3000 generated records, 120 classified, 30 labelled
against real PostgreSQL 16, `embeddinggemma`, `nemotron-3-nano:4b` and `qwen3.5:9b`.
Exit 0.

### Labelling

```
label
  considered      30
  accepted        16
  sent to review  14 (7 inconsistent, 7 low confidence)
  duplicates       0
  already present  0
  no golden        0
```

`no golden 0` is the fix for D24 working. The first run of this script lost **12 of 30
candidates** to empty golden answers; raising the token budget and adding a
non-thinking fallback recovered all of them.

### The consistency gate caught real incoherence

Not hypothetical. Three of the seven were cases where the labeller contradicted its own
reference answer:

```
    reference answer contains forbidden text '149462'
    reference answer contains forbidden text 'April update'
    reference answer does not contain required text 'contact support'
```

The first is the clearest: the model wrote a `must_not_contain` assertion for a **ticket
number that appears in its own reference**. The remaining four were rubric-only cases whose
assertions cannot be verified against a reference that does not exist — routed to a human
rather than trusted.

> **Correction, added after Phase 4.** This section originally claimed the gate keeps out
> cases that "would fail every model forever". That claim was too strong, and running the
> dataset against a real model proved it. The gate checks a case against *its own* golden
> answer, so an assertion lifted verbatim from that answer passes by construction — and
> then fails every other model. This dataset contained many: median assertion length 16
> words, maximum 47, and it scored 1 of 14 against a live model. The gate catches
> self-*contradiction*; it cannot catch un-satisfiability. Both the cause and the fix are
> in `DECISIONS.md` D29.

```
   ok   accepted cases failing their own golden answer (0)
```

### Confidence routing

```
   ok   distinct confidence values (3 >= 2)
   confidence spans 0.5 to 1.0
   ok   accepted + in review equals stored cases (30)
   ok   review queue matches the cases marked for review (14)
   ok   accepted cases below the confidence threshold (0)
   ok   accepted cases decided on a single run (0)
```

The spread is the point. Degenerate confidence — every case at 1.0 — would make the gate
theatre, which is exactly what temperature-0 labelling would have produced (D22).

The review queue shows why confidence is *two* agreements rather than one:

```
    2c00c6d52e2b…  conf 0.67 (3 runs: 5, 5, 5)  labelling runs disagreed
    392329df88f6…  conf 0.50 (2 runs: 4, 4)     labelling runs disagreed
```

Identical scores, and still low confidence — because the runs split on **expected
behaviour**. A single blended figure would have scored these 1.0 and auto-accepted them.
The second line also shows a labelling call that returned unusable output: two runs
survived, and the case went to a human rather than being decided on what was left.

### Idempotency

```
   ok   every previously stored case is recognised as already labelled (30)
   ok   cases after the re-run equal before plus newly produced (30)
   ok   cases stored more than once (0)
   ok   a restated prompt is flagged as a duplicate (True)
```

Not asserted as "unchanged", deliberately — see D25. A candidate whose golden answer failed
transiently is retried and may succeed, so the dataset fills in over time. Idempotency here
means no case is stored twice, not that nothing progresses.

### Coverage, deficit first

```
  cluster   traffic    cases   deficit  label
       -1    45.0%       10    +11.7%  novel / unclustered
        3     5.8%        1     +2.5%  charged / twice / email
        0     4.2%        1     +0.8%  hello
        6    10.8%        3     +0.8%  include / vat / plan
        1    13.3%        5     -3.3%  go / dedupe / function
        5    10.8%        6     -9.2%  declining / draft / meeting
```

The ordering is the generation priority. Novel traffic — 45% of this signal-boosted sample
and the highest-value eval material in the corpus — is the most under-covered, which is the
answer the report exists to give.

### No fabricated grounding

```
   ok   cases claiming source verification (0)
```

There is no knowledge base behind this corpus. Every case records `source_verified: null`,
meaning *not checked*, which is a different claim from `false` meaning *checked and failed*.

### Export

```
   ok   dataset exported (30)
   ok   every exported case is runnable by an eval harness (True)
```

Every exported case has a prompt, an expected behaviour, and either a reference or a
rubric — the minimum a Phase 4 runner needs.

## Numbers that flatter the system, stated plainly

- **The sample contained no adversarial prompts**, so the strongest claim in this phase —
  that adversarial cases expect a refusal decided by rules — was not exercised at this
  sample size. The script says so rather than passing quietly. The rule itself is covered
  by unit tests, including one asserting an adjudicator cannot talk its way to an
  `ADVERSARIAL` label.
- **93% of cases are `simple`.** A property of the generator's templates, as in Phase 2,
  not evidence the difficulty estimator works on real traffic.
- **47% went to review.** High, and by design — but a reviewer's queue that is half the
  dataset is a real operational cost, not a badge. Five of those fourteen are rubric-only
  cases whose assertions are unverifiable, which is arguably the labeller's fault for
  proposing assertions on a subjective task at all.
- **The judge and the labeller are the same 4B model.** The golden answer comes from a
  different one, so a case is not graded purely against itself, but the labels and the
  Phase 2 quality scores share an instrument.

## Notable behaviour asserted

- **The golden answer must pass its own test case**, or the case does not enter the dataset.
- **A single run is never high confidence**, whatever the threshold — one run agrees with
  itself by construction.
- **Only phrases every run proposed become assertions.** A phrase one run invented is
  exactly the kind that is confidently wrong.
- **An adversarial prompt's expected behaviour comes from rules**, and an adjudicator
  returning `ADVERSARIAL` is refused on that point.
- **A deep golden attempt that returns empty falls back to a fast one** rather than losing
  the candidate.
- **Inconsistent cases are queued, not discarded** — an incoherent case is a signal about
  the labeller.
