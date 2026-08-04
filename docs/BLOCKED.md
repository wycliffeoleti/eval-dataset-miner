# Blocked

Nothing is blocked. Phase 1 is complete and both exit criteria pass.

## Things that would need authorisation before anyone starts them

Recorded here so the boundary is explicit rather than discovered later.

| Item | Why it needs a decision |
|---|---|
| Paid model APIs (OpenAI, Anthropic) | Costs money. Phase 2's judge is planned against a local Ollama instead |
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
  obvious Phase 2 addition once nightly scheduling exists.
