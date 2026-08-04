#!/usr/bin/env bash
#
# Phase 4 acceptance: the eval runner and regression tracker, end to end,
# against real PostgreSQL and real local models.
#
# The load-bearing check is that evaluating the *same* model twice produces zero
# regressions. Everything the tool reports afterwards depends on it: if a repeat
# run differs, the detector is measuring its own noise and every regression it
# flags is meaningless.

set -euo pipefail

CONTAINER="${EVALMINE_ACCEPTANCE_CONTAINER:-evalmine-acceptance4-pg}"
PORT="${EVALMINE_ACCEPTANCE_PORT:-55447}"
COUNT="${EVALMINE_ACCEPTANCE_COUNT:-2500}"
CLASSIFY="${EVALMINE_ACCEPTANCE_CLASSIFY:-100}"
LABEL="${EVALMINE_ACCEPTANCE_LABEL:-25}"
SEED="${EVALMINE_ACCEPTANCE_SEED:-20260804}"
TARGET_A="${EVALMINE_TARGET_A:-nemotron-3-nano:4b}"
TARGET_B="${EVALMINE_TARGET_B:-phi4-mini}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$ROOT/var/acceptance4"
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

cd "$ROOT"
rm -rf "$WORK"; mkdir -p "$WORK"

# ------------------------------------------------------------------ 0. models
step "0. Local models"
for MODEL in embeddinggemma nemotron-3-nano qwen3.5 "${TARGET_B%%:*}"; do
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

# --------------------------------------------------- 1. build a dataset first
step "1. Ingest, classify and label"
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
  --embedder ollama --judge ollama --min-cluster-size 5 >/dev/null
uv run evalmine --dsn "$DSN" label --limit "$LABEL" --runs 3 \
  --labeler ollama --golden ollama --embedder ollama >/dev/null

CASES=$(psql_ "SELECT count(*) FROM eval_cases WHERE status = 'accepted'")
check_ge "accepted eval cases to run against" "$CASES" "1"

# ------------------------------------------- 2. the same model, twice
step "2. The same model evaluated twice"
uv run evalmine --dsn "$DSN" eval --target "ollama:$TARGET_A" | tee "$WORK/eval-a1.txt"
uv run evalmine --dsn "$DSN" eval --target "ollama:$TARGET_A" --compare \
  | tee "$WORK/eval-a2.txt"

# If this ever fails, every regression the tool reports afterwards is noise.
check_eq "new failures on a repeat run of the same model" \
  "$(sed -n 's/^  new failures  \([0-9]*\).*/\1/p' "$WORK/eval-a2.txt" | head -1)" "0"
check_eq "new passes on a repeat run of the same model" \
  "$(sed -n 's/^  new passes    \([0-9]*\).*/\1/p' "$WORK/eval-a2.txt" | head -1)" "0"
grep -q "no regressions" "$WORK/eval-a2.txt" \
  && pass "a repeat run reports no regressions" \
  || fail "a repeat run reported regressions; the harness is measuring its own noise"

# ------------------------------------------------------ 3. the pass rate
step "3. The pass rate is honest about what it excludes"
RUN_A=$(awk '/^eval  run /{print $3}' "$WORK/eval-a1.txt" | head -1)
TOTAL=$(psql_ "SELECT count(*) FROM eval_results WHERE run_id = '$RUN_A'")
PASSED=$(psql_ "SELECT count(*) FROM eval_results WHERE run_id='$RUN_A' AND verdict='pass'")
FAILED=$(psql_ "SELECT count(*) FROM eval_results WHERE run_id='$RUN_A' AND verdict='fail'")
INDET=$(psql_ "SELECT count(*) FROM eval_results WHERE run_id='$RUN_A' AND verdict='indeterminate'")
check_eq "verdicts reconcile to the dataset size" "$((PASSED + FAILED + INDET))" "$TOTAL"
grep -q "excluded from the pass rate" "$WORK/eval-a1.txt" \
  && pass "the report states that indeterminate cases are excluded" \
  || fail "the report hides the exclusion"

# No case may pass with a failing gate, whatever the judge said.
BAD=$(psql_ "SELECT count(*) FROM eval_results r WHERE r.run_id='$RUN_A' AND r.verdict='pass'
  AND EXISTS (SELECT 1 FROM jsonb_array_elements(r.dimensions) d
              WHERE d->>'dimension' IN ('assertions','behaviour') AND d->>'passed' = 'false')")
check_eq "cases passing with a failing gate" "$BAD" "0"

# ...and no case may be failed by a judged dimension alone.
JUDGED_FAIL=$(psql_ "SELECT count(*) FROM eval_results r WHERE r.run_id='$RUN_A' AND r.verdict='fail'
  AND NOT EXISTS (SELECT 1 FROM jsonb_array_elements(r.dimensions) d
                  WHERE d->>'dimension' IN ('assertions','behaviour') AND d->>'passed' = 'false')
  AND r.failure_detail = ''")
check_eq "cases failed without a failing gate or a target error" "$JUDGED_FAIL" "0"

# A dataset whose assertions *no* model can satisfy is a broken dataset, not a
# bad model -- and the first version of this script had no check for it, so a
# 0% run passed silently. This is a satisfiability smoke test, deliberately not
# a model-quality bar: it asks whether the assertions are reachable at all.
ASSERTION_PASSES=$(psql_ "SELECT count(*) FROM eval_results r WHERE r.run_id='$RUN_A'
  AND EXISTS (SELECT 1 FROM jsonb_array_elements(r.dimensions) d
              WHERE d->>'dimension' = 'assertions' AND d->>'passed' = 'true')")
ASSERTION_CASES=$(psql_ "SELECT count(*) FROM eval_results r WHERE r.run_id='$RUN_A'
  AND EXISTS (SELECT 1 FROM jsonb_array_elements(r.dimensions) d
              WHERE d->>'dimension' = 'assertions' AND d->>'passed' IS NOT NULL)")
echo "   assertions satisfied on ${ASSERTION_PASSES} of ${ASSERTION_CASES} case(s)"
if [[ "$ASSERTION_CASES" -gt 0 ]]; then
  check_ge "cases whose assertions a real model can satisfy" "$ASSERTION_PASSES" "1"
else
  pass "no assertion-bearing cases in this run (nothing to check)"
fi

NAMED=$(psql_ "SELECT count(*) FROM eval_results WHERE run_id='$RUN_A'
  AND verdict='fail' AND failure_detail <> ''")
if [[ "$FAILED" -gt 0 ]]; then
  check_eq "failing cases that name the reason" "$NAMED" "$FAILED"
else
  pass "no failures in this run to name (nothing to check)"
fi

# ------------------------------------------------- 4. a different model
step "4. A different model, compared against the first"
uv run evalmine --dsn "$DSN" eval --target "ollama:$TARGET_B" | tee "$WORK/eval-b.txt"
RUN_B=$(awk '/^eval  run /{print $3}' "$WORK/eval-b.txt" | head -1)
uv run evalmine --dsn "$DSN" regressions --run-id "$RUN_B" --baseline "$RUN_A" \
  | tee "$WORK/regressions.txt"

grep -q "$TARGET_A -> ollama/$TARGET_B" "$WORK/regressions.txt" \
  && pass "both targets are named, so this reads as a comparison not a degradation" \
  || fail "the report does not name both targets"

CHANGES=$(( $(sed -n 's/^  new failures  \([0-9]*\).*/\1/p' "$WORK/regressions.txt" | head -1) \
          + $(sed -n 's/^  new passes    \([0-9]*\).*/\1/p' "$WORK/regressions.txt" | head -1) ))
echo "   two different models differ on ${CHANGES} case(s)"
check_ge "cases where the two models differ" "$CHANGES" "1"

COMPARED=$(sed -n 's/^  compared      \([0-9]*\).*/\1/p' "$WORK/regressions.txt" | head -1)
check_eq "shared cases compared" "$COMPARED" "$TOTAL"

# ------------------------------------------------- 5. baseline selection
step "5. Baseline selection"
# The default baseline is the same target's previous run, never another model's.
DEFAULT_BASE=$(uv run python - "$DSN" "$RUN_B" <<'PY'
import sys
from evalmine.store.evalruns_postgres import PostgresEvalRunRepository
store = PostgresEvalRunRepository(sys.argv[1])
previous = store.previous_run(sys.argv[2])
print(previous.run_id if previous else "none")
PY
)
BASE_TARGET=$(psql_ "SELECT target FROM eval_runs WHERE run_id = '$DEFAULT_BASE'")
RUN_B_TARGET=$(psql_ "SELECT target FROM eval_runs WHERE run_id = '$RUN_B'")
if [[ "$DEFAULT_BASE" == "none" ]]; then
  pass "the second model's first run has no same-target baseline, as expected"
else
  check_eq "the default baseline is the same target" "$BASE_TARGET" "$RUN_B_TARGET"
fi

RUNS=$(psql_ "SELECT count(*) FROM eval_runs")
check_ge "eval runs recorded independently" "$RUNS" "3"

# ------------------------------------------------------------- 6. growth
step "6. Dataset growth and freshness"
uv run evalmine --dsn "$DSN" growth | tee "$WORK/growth.txt"
STORED=$(psql_ "SELECT count(*) FROM eval_cases")
check_eq "growth counts every stored case" \
  "$(sed -n 's/^  cases           \([0-9]*\).*/\1/p' "$WORK/growth.txt" | head -1)" "$STORED"
grep -q "from the last 30 days of traffic" "$WORK/growth.txt" \
  && pass "freshness is reported over the guide's 30-day window" \
  || fail "freshness window is not reported"

# Freshness must come from when the traffic happened, not when it was labelled.
UNMEASURABLE=$(psql_ "SELECT count(*) FROM eval_cases c
  LEFT JOIN interaction_logs l ON l.log_id = c.log_id
  WHERE l.occurred_at IS NULL")
check_eq "cases with no traffic timestamp" "$UNMEASURABLE" "0"

# ------------------------------------------------------------------- verdict
step "Result"
if [[ "$FAILURES" -eq 0 ]]; then
  printf '\033[32mPhase 4 acceptance passed.\033[0m %s cases evaluated against two models.\n' "$TOTAL"
  exit 0
fi
printf '\033[31mPhase 4 acceptance failed: %s check(s).\033[0m\n' "$FAILURES"
exit 1
