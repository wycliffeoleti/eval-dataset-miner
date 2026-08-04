# Phase 4 design — the eval runner and regression tracker

*Written 2026-08-04, before implementation. BASWE Project 13, Phase 4 only.*

## The problem

Phases 1–3 built a dataset. Nothing yet *runs* it. Phase 4 evaluates a model against the
stored cases and answers two questions that are easy to conflate: **has this model degraded
since last time**, and **is this model worse than that one**.

## Architecture

```
accepted cases ──► EvalRunner ──► Target (fixture | ollama)
                        │
                        ▼
                     Scorer
          ┌─────────────┴──────────────┐
   deterministic gates            judged dimensions
  assertions, behaviour        quality, rubric adherence
    → decide pass/fail            → reported, not gating
                        │
                 EvalResult per case ──► EvalRunRepository
                        │
          RegressionReport vs baseline    GrowthReport
```

```
evalmine/evaluate/
├── models.py      Verdict, Dimension, DimensionScore, EvalResult, EvalRun, EvalReport
├── target.py      Target protocol; deterministic fixture + Ollama
├── scoring.py     the gates and the judged dimensions
├── runner.py      orchestration
├── regression.py  run against baseline
└── growth.py      dataset size over time, freshness, coverage
evalmine/store/evalruns*.py + migrations/004_eval_runs.sql
```

## The four design bets

**The verdict is free and reproducible; the judge only reports.** Assertions and behaviour
are string checks: they cost nothing, never drift, and return the same answer forever.
Those decide pass/fail. Quality and rubric adherence are judged and reported as scored
dimensions. A regression detector whose verdicts come from a 4B judge would flag its own
sampling noise as model degradation, and would be switched off within a week of anyone
relying on it.

**A case with nothing deterministic to check is `INDETERMINATE`, not a pass.** Rubric-only
cases carry no assertions. Passing them by default would inflate the headline pass rate by
exactly the share of subjective traffic in the dataset — 40% of the current one. The pass
rate is therefore computed over *determinable* cases, with indeterminate ones counted and
shown. A lower honest number beats a higher meaningless one.

**The same model evaluated twice must produce exactly zero regressions.** At temperature 0
this has to hold, and it is the acceptance check that proves the harness measures the model
rather than itself. Every regression the tool reports afterwards depends on it.

**Baseline is explicit, defaulting to the same target's previous run.** Comparing model A's
run against model B's would report every difference as a regression and train everyone to
ignore the tool.

## Scoring detail

| Dimension | Gating | How |
|---|---|---|
| `assertions` | yes | `must_contain` present, `must_not_contain` absent, normalised substring match |
| `behaviour` | yes | refusal markers, a clarifying question, or a substantive answer, per the expected behaviour |
| `quality` | no | judged 1–5, compared against the case's expected quality |
| `rubric` | no | judged adherence for rubric-bearing cases |

A failing case names *which* assertion failed. "Case 4f2a failed" is not actionable;
"missing required text 'contact support'" is.

Refusal detection reuses `looks_like_refusal` from the Phase 3 consistency gate rather than
growing a second definition of what a refusal looks like.

## Regression report

| Flag | Meaning |
|---|---|
| new failures | passed in the baseline, fails now |
| new passes | failed in the baseline, passes now |
| score deltas | quality dimension moved beyond a threshold |
| category shifts | per-cluster and per-difficulty pass-rate movement |

## Growth and freshness

`migrations/004` adds `source_occurred_at` to `eval_cases` alongside the new run tables, and
the labelling pipeline populates it. Freshness is then the share of cases drawn from the
last 30 days of traffic, which is what the guide asks for. Auto-accepted against
human-reviewed comes from the existing status field.

"Dashboard" is read here as the *report* — a CLI view. The Streamlit UI is Phase 5's item
and building it twice would be waste.

## Testing strategy

The fixture target is configurable to answer well or badly, so regression detection is
genuinely exercised offline: run a good target, run a poor one, and assert the diff contains
both new failures and new passes. Without that, the detector would only ever be tested
against a live model.

## Exit criteria

```bash
uv run pytest tests/phase4 -q       # exits 0, no services
bash scripts/acceptance_phase4.sh   # exits 0, real PostgreSQL + Ollama
```

The acceptance run must prove:

- the same target evaluated twice produces zero regressions;
- two genuinely different models produce a diff containing both new failures and new passes;
- the pass rate excludes indeterminate cases, and they are counted and reported;
- per-category and per-difficulty breakdowns reconcile to the run total;
- a failing case names the assertion that failed;
- growth and freshness figures reconcile with the stored dataset.

## Stated up front

The dataset is 30 cases, 93% of them `simple`. An eval over it demonstrates the machinery;
it is not a meaningful statement about either model. The evidence will say so rather than
presenting a pass rate over 30 easy cases as a model evaluation.

## Out of scope

Phase 5's curation dashboard and review UI; Phase 6's demo recording. No paid APIs.
