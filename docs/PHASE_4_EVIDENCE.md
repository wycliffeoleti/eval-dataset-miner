# Phase 4 evidence — the eval runner and regression tracker

**Exit criterion:** `uv run pytest tests/phase4 -q` exits 0 **and**
`bash scripts/acceptance_phase4.sh` exits 0. **Both met.**

```
889 passed, 86 skipped        # whole project, no services at all
975 passed                    # with PostgreSQL and Ollama reachable
111 passed,  4 skipped        # tests/phase4 alone, no services
```

## Guide requirements

| Guide requirement (Phase 4) | Where | Evidence |
|---|---|---|
| A configurable runner taking any model endpoint | `evaluate/target.py` | `Target` protocol; `--target ollama:<model>` or `fixture:<quality>` |
| Run the full eval dataset against it | `evaluate/runner.py` | 15 accepted cases, twice per target |
| Score each response using the stored rubrics and metrics | `evaluate/scoring.py` | Four dimensions; assertions and behaviour gate, quality and rubric report |
| Pass/fail rates per category | `EvalReport.by_cluster` | Per-cluster table below |
| …per difficulty level | `EvalReport.by_difficulty` | Per-difficulty table below |
| …per metric dimension | `EvalReport.by_dimension` | assertions 6/10, behaviour 11/15 |
| Compare each run against the previous run | `evaluate/regression.py` | Default baseline is the same target's previous run |
| Flag new failures | `RegressionReport.new_failures` | 1 found across models, named with its reason |
| Flag new passes | `RegressionReport.new_passes` | Reported alongside |
| Flag score changes above a threshold | `RegressionReport.score_changes` | Quality delta ≥ 1.0 by default |
| Flag category-level performance shifts | `RegressionReport.category_shifts` | `cluster 0  33% -> 0% (-33%)` |
| Total test cases over time | `evaluate/growth.py` | Cumulative curve by day |
| Distribution by category and difficulty | `GrowthReport` | Below |
| Auto-labeled vs human-reviewed counts | `GrowthReport` | 15 accepted, 10 in review |
| Coverage heatmap of well-tested vs sparse clusters | `labeling/coverage.py` | Built in Phase 3, deficit-ordered |
| Dataset freshness from the last 30 days of traffic | `GrowthReport.freshness` | 100%, from `occurred_at` not `created_at` |

The guide describes these last items as a "dashboard". They are built as a report — the
Streamlit UI is Phase 5's item and building it twice would be waste.

## Acceptance run

`bash scripts/acceptance_phase4.sh` — the full pipeline (ingest → classify → label), then
three eval runs across two local models against real PostgreSQL 16. Exit 0.

### The load-bearing check: the same model, twice

```
regressions  eval-0bc5e59052b3 vs eval-7c23fa98ec65
  targets       ollama/nemotron-3-nano:4b -> ollama/nemotron-3-nano:4b
  compared      15 shared case(s)
  new failures  0
  new passes    0
  unchanged     15
  VERDICT       no regressions
```

Everything else in this phase depends on this. If a repeat run differed, the harness would
be measuring its own sampling noise and every regression it reported afterwards would be
meaningless.

### A different model

```
regressions  eval-dcdff02a10a2 vs eval-7c23fa98ec65
  targets       ollama/nemotron-3-nano:4b -> ollama/phi4-mini
  compared      15 shared case(s)
  new failures  1
  new passes    0
  unchanged     14
    REGRESSED  3471ffdb6215…  missing required text 'android'
  category shifts
    cluster cluster 0        33% -> 0% (-33%)
  VERDICT       regressions found
```

Both targets are named in the header, because a model *comparison* and a model
*degradation* look identical in a diff and mean entirely different things. The failure
names what broke — `missing required text 'android'` — rather than only that something did.

### The eval report

```
eval  run eval-7c23fa98ec65
  target        ollama/nemotron-3-nano:4b
  cases         15
  passed        5
  failed        8
  indeterminate 2 (excluded from the pass rate)
  pass rate     38.5% of 13 determinable
  by difficulty
    simple              5/13     38.5%  (2 indeterminate)
  by dimension
    assertions          6/10     60.0%
    behaviour          11/15     73.3%
  by cluster
    1                   0/3       0.0%
    2                   0/1       0.0%
    5                   0/1       0.0%
    0                   1/3      33.3%
    -1                  2/3      66.7%  (2 indeterminate)
```

The two indeterminate cases are rubric-only ones whose golden answer shared no topic word
with the question, so no deterministic assertion could be derived. They are counted and
excluded rather than passed — see D28 and D29.

Clusters are ordered worst first. The point of a breakdown is finding where it broke.

### The scorer's contract, checked against the database

```
   ok   cases passing with a failing gate (0)
   ok   cases failed without a failing gate or a target error (0)
   ok   failing cases that name the reason (8)
   ok   verdicts reconcile to the dataset size (15)
```

The first two are the design in D27 stated as SQL: no case passes with a broken gate, and
no case is failed by a judged dimension alone. The judge scores; it never decides.

### Dataset satisfiability

```
   assertions satisfied on 6 of 10 case(s)
   ok   cases whose assertions a real model can satisfy (6 >= 1)
```

This check exists because the first version of this script did not have it, and a **0%
run passed silently**. A dataset whose assertions no model can satisfy is a broken dataset,
not a bad model. Deliberately a satisfiability smoke test rather than a quality bar: there
is no honest basis here for asserting how well a 4B model *should* score.

### Growth and freshness

```
dataset growth
  cases           25
  accepted        15
  in review       10 (40.0%)
  freshness       100.0% from the last 30 days of traffic
  traffic window  2026-07-18 to 2026-07-31
  by difficulty
    simple              24  96.0%
    moderate             1  4.0%
```

Freshness is measured from when the *traffic* happened, not when the case was labelled.
Re-labelling an old interaction does not make it fresh, and `created_at` would say
otherwise. 100% here is a property of a corpus generated over a 14-day window, not evidence
that the mining keeps a dataset current — that claim needs traffic older than the window to
test against.

## What this run does not show

- **15 cases, 96% of them `simple`.** This demonstrates the machinery. It is not a
  meaningful evaluation of either model, and a 38.5% pass rate over 13 easy cases should
  not be read as one.
- **The two models differed on one case.** Enough to exercise the detector, nowhere near
  enough to rank them.
- **No adversarial cases reached the dataset in this run**, so the refusal-behaviour path
  was exercised by unit tests rather than live.
- **Freshness cannot fail here.** Every case comes from a 14-day corpus inside a 30-day
  window, so the metric is computed correctly but never stressed.

## The defect this phase found in Phase 3

The first acceptance run scored **1 of 14**, and the second **0 of 15**. Neither was the
model failing — the dataset's assertions were nearly unsatisfiable. Phase 3 had been
lifting whole sentences from golden answers to use as `must_contain` assertions (median 16
words, maximum 47), and a first attempt at fixing it picked the *longest* words from the
reference, which are the most ornate rather than the most topical: `chronologically`,
`connectivity`.

Assertions now come from the overlap between the question and its reference answer —
`('history', 'payment')` — and are capped at 8 words. Measured on live model pairs,
reference-only terms were satisfied 2 of 8; prompt-overlap terms 3 of 4. In the acceptance
run the assertions dimension went from **0 of 12** to **6 of 10**.

This also exposed a limit of the Phase 3 consistency gate, and that document has been
corrected: the gate catches a case that contradicts *itself*, and cannot catch one that no
other model can satisfy. Finding that needed a real eval run — which is the argument for
this phase existing. Full account in `DECISIONS.md` D29.
