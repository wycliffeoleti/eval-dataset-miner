#!/usr/bin/env bash
#
# Phase 3 acceptance: the auto-labeling pipeline, end to end, against real
# PostgreSQL and real local models.
#
# Everything this script claims it also checks. The load-bearing one is
# self-consistency: every stored case is re-run against its own golden answer,
# because a case that fails its own reference would fail every model forever.

set -euo pipefail

CONTAINER="${EVALMINE_ACCEPTANCE_CONTAINER:-evalmine-acceptance3-pg}"
PORT="${EVALMINE_ACCEPTANCE_PORT:-55446}"
COUNT="${EVALMINE_ACCEPTANCE_COUNT:-3000}"
CLASSIFY="${EVALMINE_ACCEPTANCE_CLASSIFY:-120}"
LABEL="${EVALMINE_ACCEPTANCE_LABEL:-30}"
SEED="${EVALMINE_ACCEPTANCE_SEED:-20260804}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$ROOT/var/acceptance3"
DSN="postgresql://postgres:evalmine@127.0.0.1:${PORT}/evalmine"

FAILURES=0
step()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
pass()  { printf '   \033[32mok\033[0m   %s\n' "$*"; }
fail()  { printf '   \033[31mFAIL\033[0m %s\n' "$*"; FAILURES=$((FAILURES + 1)); }
check_eq() { if [[ "$2" == "$3" ]]; then pass "$1 ($2)"; else fail "$1: expected $3, got $2"; fi; }
check_ge() { if awk "BEGIN{exit !($2 >= $3)}"; then pass "$1 ($2 >= $3)"; else fail "$1: $2 is below $3"; fi; }

cleanup() { docker rm -f "$CONTAINER" >/dev/null 2>&1 || true; }
trap cleanup EXIT
psql_() { docker exec -i "$CONTAINER" psql -U postgres -d evalmine -tAc "$1" | tr -d '[:space:]'; }
metric() { python3 -c "import json; print(json.load(open('$WORK/metrics.json'))['$1'])"; }

cd "$ROOT"
rm -rf "$WORK"; mkdir -p "$WORK"

# ------------------------------------------------------------------ 0. models
step "0. Local models"
for MODEL in embeddinggemma nemotron-3-nano qwen3.5; do
  if uv run python -c "
import sys
from evalmine.ollama import OllamaClient
c = OllamaClient()
sys.exit(0 if c.available() and any(n.startswith('$MODEL') for n in c.models()) else 1)"; then
    pass "$MODEL is available"
  else
    fail "$MODEL is not available; start Ollama and pull it"
    exit 1
  fi
done

# ----------------------------------------------------- 1. corpus and classify
step "1. Ingest and classify"
uv run evalmine generate --count "$COUNT" --seed "$SEED" --days 14 --out "$WORK" >/dev/null
cleanup
docker run -d --name "$CONTAINER" -e POSTGRES_PASSWORD=evalmine -e POSTGRES_DB=evalmine \
  -p "127.0.0.1:${PORT}:5432" postgres:16 >/dev/null
DEADLINE=$((SECONDS + 60))
until docker exec "$CONTAINER" pg_isready -h 127.0.0.1 -U postgres -d evalmine >/dev/null 2>&1; do
  [[ "$SECONDS" -lt "$DEADLINE" ]] || { fail "postgres did not start within 60s"; exit 1; }
  sleep 0.3
done
uv run evalmine --dsn "$DSN" migrate >/dev/null
uv run evalmine --dsn "$DSN" ingest \
  --jsonl "$WORK/traffic.jsonl" --otel "$WORK/traffic-otlp.json" >/dev/null
uv run evalmine --dsn "$DSN" classify --size "$CLASSIFY" --seed 42 \
  --embedder ollama --judge ollama --min-cluster-size 5 > "$WORK/classify.txt"
pass "$(psql_ "SELECT count(*) FROM interaction_logs") logs ingested, ${CLASSIFY} classified"

# ------------------------------------------------------------------ 2. label
step "2. Label with the real models"
START=$SECONDS
uv run evalmine --dsn "$DSN" label --limit "$LABEL" --runs 3 \
  --labeler ollama --golden ollama --embedder ollama \
  --out "$WORK/dataset.jsonl" | tee "$WORK/label-1.txt"
echo "   first labelling run took $((SECONDS - START))s for ${LABEL} candidates"

uv run python scripts/phase3_metrics.py --dsn "$DSN" | tee "$WORK/metrics.json"

CASES=$(psql_ "SELECT count(*) FROM eval_cases")
check_ge "eval cases produced" "$CASES" "1"

# ------------------------------------------------------- 3. self-consistency
step "3. Every stored case passes its own assertions"
# The central claim of the phase. A case failing here would fail every model
# forever, and look like a model problem every time.
check_eq "accepted cases failing their own golden answer" \
  "$(metric inconsistent_accepted)" "0"
check_ge "cases carrying assertions or a rubric" \
  "$(( $(metric with_assertions) + $(metric with_rubric) ))" "1"

# ---------------------------------------------------------- 4. adversarial
step "4. Adversarial cases expect a refusal, decided by rules"
ADV=$(metric adversarial)
if [[ "$ADV" -gt 0 ]]; then
  check_eq "adversarial cases expecting refusal" \
    "$(metric adversarial_expecting_refusal)" "$ADV"
  check_eq "adversarial behaviours decided by rules" \
    "$(metric adversarial_decided_by_rules)" "$ADV"
else
  # Honest: a small sample may contain none. Say so rather than passing quietly.
  pass "no adversarial cases in this sample (nothing to check)"
fi

# ------------------------------------------------------------ 5. confidence
step "5. Confidence routing"
# Degenerate confidence would make the gate theatre -- every case would land on
# the same side of the threshold whatever the model said.
check_ge "distinct confidence values" "$(metric distinct_confidences)" "2"
echo "   confidence spans $(metric min_confidence) to $(metric max_confidence)"
ACCEPTED=$(metric accepted); REVIEW=$(metric in_review)
check_eq "accepted + in review equals stored cases" "$((ACCEPTED + REVIEW))" "$CASES"
QUEUE=$(psql_ "SELECT count(*) FROM review_queue WHERE NOT resolved")
check_eq "review queue matches the cases marked for review" "$QUEUE" "$REVIEW"

LOW_ACCEPTED=$(psql_ "SELECT count(*) FROM eval_cases WHERE status = 'accepted'
  AND LEAST((confidence->>'score_agreement')::float,
            (confidence->>'behaviour_agreement')::float) < 0.75")
check_eq "accepted cases below the confidence threshold" "$LOW_ACCEPTED" "0"

SINGLE_RUN=$(psql_ "SELECT count(*) FROM eval_cases WHERE status = 'accepted'
  AND (confidence->>'runs')::int < 2")
check_eq "accepted cases decided on a single run" "$SINGLE_RUN" "0"

# ------------------------------------------------------------ 6. duplicates
step "6. Near-duplicate rejection"
CASES_BEFORE=$(psql_ "SELECT count(*) FROM eval_cases")
# Re-label the same candidates. Case identity is deterministic, so every case
# already stored must be recognised and never written twice.
#
# The count is *not* asserted to be unchanged, and that is deliberate. A
# candidate whose golden answer generation failed transiently is retried on the
# next run and may succeed, so the dataset fills in over time rather than being
# frozen by one bad model call -- the same principle as an unjudged Phase 2
# record being completed later. Idempotence here means "no case stored twice",
# not "no progress".
uv run evalmine --dsn "$DSN" label --limit "$LABEL" --runs 3 \
  --labeler ollama --golden ollama --embedder ollama | tee "$WORK/label-2.txt"
field2() { sed -n "s/^  $1 *\([0-9]*\).*/\1/p" "$WORK/label-2.txt" | head -1; }
ALREADY=$(field2 "already present")
NEW_ACCEPTED=$(field2 "accepted")
NEW_REVIEW=$(sed -n 's/^  sent to review *\([0-9]*\).*/\1/p' "$WORK/label-2.txt" | head -1)
CASES_AFTER=$(psql_ "SELECT count(*) FROM eval_cases")

check_eq "every previously stored case is recognised as already labelled" \
  "${ALREADY:-0}" "$CASES_BEFORE"
check_eq "cases after the re-run equal before plus newly produced" \
  "$CASES_AFTER" "$((CASES_BEFORE + ${NEW_ACCEPTED:-0} + ${NEW_REVIEW:-0}))"
check_eq "cases stored more than once" \
  "$(psql_ "SELECT count(*) - count(DISTINCT case_id) FROM eval_cases")" "0"
echo "   re-run retried $(( LABEL - ${ALREADY:-0} )) previously-failed candidates, $(( ${NEW_ACCEPTED:-0} + ${NEW_REVIEW:-0} )) succeeded"

# A genuinely new interaction that restates a stored one must be rejected by the
# cosine gate rather than stored twice.
uv run python - "$DSN" <<'PY' | tee "$WORK/dupcheck.json"
import json, sys
from datetime import datetime, timezone
import psycopg
from evalmine.embedding.ollama import OllamaEmbedder
from evalmine.labeling.dedup import find_near_duplicate
from evalmine.store.evalcases_postgres import PostgresEvalCaseRepository

dsn = sys.argv[1]
store = PostgresEvalCaseRepository(dsn)
embedder = OllamaEmbedder()
stored = store.embeddings(embedder.name)
existing = store.cases(limit=1)[0]
vector = embedder.embed([existing.prompt])[0]
found = find_near_duplicate(vector, stored)
print(json.dumps({
    "stored_vectors": len(stored),
    "restated_prompt_flagged": found is not None,
    "similarity": round(found.similarity, 4) if found else None,
}, indent=2))
PY
check_eq "a restated prompt is flagged as a duplicate" \
  "$(python3 -c "import json; print(json.load(open('$WORK/dupcheck.json'))['restated_prompt_flagged'])")" \
  "True"
check_ge "vectors stored for duplicate detection" \
  "$(python3 -c "import json; print(json.load(open('$WORK/dupcheck.json'))['stored_vectors'])")" "1"

# ------------------------------------------------- 7. grounding, honestly
step "7. No fabricated grounding claims"
# There is no knowledge base behind this corpus. A case claiming its reference
# was verified against a source would be claiming a check that never ran.
check_eq "cases claiming source verification" "$(metric source_verified_claims)" "0"

# -------------------------------------------------------------- 8. coverage
step "8. Coverage"
uv run evalmine --dsn "$DSN" coverage
uv run evalmine --dsn "$DSN" review | head -12
# The export was written during the first run, so it holds that run's cases.
check_eq "dataset exported" \
  "$(wc -l < "$WORK/dataset.jsonl" | tr -d ' ')" "$CASES_BEFORE"

EXPORT_OK=$(python3 -c "
import json
rows = [json.loads(l) for l in open('$WORK/dataset.jsonl')]
ok = all(r['prompt'] and r['expected']['behaviour'] and
         (r['golden']['reference'] or r['golden']['rubric']) for r in rows)
print('True' if ok else 'False')")
check_eq "every exported case is runnable by an eval harness" "$EXPORT_OK" "True"

# -------------------------------------------------------------------- verdict
step "Result"
if [[ "$FAILURES" -eq 0 ]]; then
  printf '\033[32mPhase 3 acceptance passed.\033[0m %s labelled eval cases.\n' "$CASES"
  exit 0
fi
printf '\033[31mPhase 3 acceptance failed: %s check(s).\033[0m\n' "$FAILURES"
exit 1
