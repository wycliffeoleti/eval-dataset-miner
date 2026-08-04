# Blocked

Nothing is blocked. Phases 1 and 2 are complete and all four exit criteria pass.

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
- **Clustering needs a few hundred records to be meaningful.** Below roughly twice the
  projection width, PCA is skipped and HDBSCAN is clustering raw high-dimensional vectors,
  which is the configuration that collapsed (D16). Small samples are honest but coarse.
