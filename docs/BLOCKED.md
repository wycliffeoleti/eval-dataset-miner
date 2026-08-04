# Blocked

Nothing is blocked. All six phases are complete; ten exit criteria pass, and the Phase 6
recording is Wycliffe's to make from `docs/DEMO_RUNBOOK.md`.

## Things that would need authorisation before anyone starts them

Recorded here so the boundary is explicit rather than discovered later.

| Item | Why it needs a decision |
|---|---|
| Paid model APIs (OpenAI, Anthropic) | Costs money. Phase 2's judge runs against a local Ollama instead |
| Ingesting real production logs | Real user data. The redaction layer is a mitigation, not a permission |
| Any deployment or hosted service | This runs locally; the log store holds a normalized copy of prompts |
| Pushing to a remote | Not done without asking |
| spaCy / Presidio for NER redaction | Adds a large dependency tree to a layer that currently has none. See `PROJECT_GUIDE_MATRIX.md` |

## Known limitations of what is built

These are honest gaps, not blockers.

- **Local phone numbers are not redacted.** The rule requires a `+` country code by
  design; see `DECISIONS.md` D5. A locale-specific rule can be added to a TOML policy
  without touching the engine.
- **Names, addresses, and free-text entities are not redacted.** The `Detector` seam
  exists and is tested; no model ships behind it.
- **`log_id` cannot be recomputed from a stored row**, because the fingerprint is taken
  before redaction (D2). `redaction.policy_id` records which policy produced the stored
  text.
- **The store counts distinct interactions, not API calls.** Two identical calls collapse
  to one record (D1). Call volume has to be measured upstream.
- **No incremental ingest cursor.** Re-ingesting a source re-reads it in full and relies
  on deduplication. Correct, but O(source) every night; a watermark per source is the
  obvious addition once nightly scheduling exists.
- **The judge is a 4B model.** Chosen on throughput, not on judgement quality: ~5s per
  record against ~12s and ~31s for the larger local models. It orders a helpful answer
  above a dismissive one, which is the property asserted, but it is not calibrated. Every
  verdict records its `judge_id`, so a corpus can be re-judged by a better model later
  without ambiguity about which scores came from where.
- **Adversarial detection is pattern-based.** Novel attack shapes are missed until a
  pattern is added. This is a deliberate trade (D19) — the alternative fails precisely on
  the inputs it most needs to catch.
- **91% of the generated corpus classifies as `simple`.** A property of the templates, not
  of the estimator; real traffic would spread wider. Flagged because it is the one number
  in the Phase 2 evidence that flatters the system.
- **There is no auto-label accuracy figure**, deliberately. No ground truth exists for
  label correctness, and a gold set labelled by the same person who built the pipeline
  would measure consistency rather than accuracy. `NARRATIVE.md` says so where a reader
  will see it.
- **One human, two reviewer names.** `ada` and `grace` are identities in an acceptance
  script. The multi-reviewer path and the κ maths are real and exercised; the reviewers are
  not, so the agreement figure demonstrates the metric rather than measuring a team.
- **The schedule itself is untested.** Cron and systemd units are documented and unrun. What
  is verified is the job they invoke (D35).
- **The dashboard has no authentication.** Compose binds it to loopback for that reason.
  Anyone who can reach it can reject test cases as any name they type.
- **The eval dataset is 15 accepted cases, 96% of them `simple`.** Every number in the
  Phase 4 evidence demonstrates machinery rather than evaluating a model, and a 38.5% pass
  rate over 13 easy cases should not be read as a model result.
- **Freshness cannot fail as configured.** The corpus spans 14 days inside a 30-day
  window, so the metric is computed correctly and never stressed. Testing the claim that
  mining keeps a dataset current needs traffic older than the window.
- **The gates are shallow.** Assertions and behaviour catch off-topic answers, refusals and
  missing content. They cannot tell a well-argued answer from a plausible one; the judged
  dimensions carry that, as information rather than as a verdict.
- **Chain-of-thought golden answers are opt-in, and unmeasured.** `--deep` works and is
  reliable, but costs 18x. Whether it produces *better* reference answers was never
  measured — only what it costs (D24). Deciding that properly needs a quality instrument
  this project does not have.
- **No source-of-truth verification.** The guide's "verify against source data if
  available" has no source data available here. The field is tri-state so `null` means
  not checked, and the acceptance run asserts nothing claims otherwise.
- **47% of labelled cases go to review.** The gates are strict by design, but a queue that
  is half the dataset is a real operational cost. Five of fourteen in the live run were
  rubric-only cases whose assertions cannot be verified — arguably the labeller should not
  propose assertions for a subjective task at all.
- **The labeller and the Phase 2 judge are the same 4B model.** The golden answer comes
  from a different one, so a case is not graded purely against itself, but labels and
  quality scores share an instrument. Every verdict and case records the model that
  produced it, so a later re-run with a different judge is unambiguous.
- **Adversarial labelling is untested at small sample sizes.** A 30-case sample contained
  no adversarial prompts, so the acceptance run reported that it had nothing to check
  rather than passing quietly. The rule is covered by unit tests.
- **Clustering needs a few hundred records to be meaningful.** Below roughly twice the
  projection width, PCA is skipped and HDBSCAN is clustering raw high-dimensional vectors,
  which is the configuration that collapsed (D16). Small samples are honest but coarse.
