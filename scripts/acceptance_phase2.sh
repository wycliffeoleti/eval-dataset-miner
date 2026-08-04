#!/usr/bin/env bash
#
# Phase 2 acceptance: the interaction classifier, end to end, against real
# PostgreSQL and real local models.
#
# The generator records each record's true feature, so clustering quality is
# measured against ground truth rather than eyeballed. Everything this script
# claims it also checks; anything that does not hold exits non-zero.

set -euo pipefail

CONTAINER="${EVALMINE_ACCEPTANCE_CONTAINER:-evalmine-acceptance2-pg}"
PORT="${EVALMINE_ACCEPTANCE_PORT:-55445}"
COUNT="${EVALMINE_ACCEPTANCE_COUNT:-4000}"
SAMPLE="${EVALMINE_ACCEPTANCE_SAMPLE:-150}"
SEED="${EVALMINE_ACCEPTANCE_SEED:-20260804}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$ROOT/var/acceptance2"
DSN="postgresql://postgres:evalmine@127.0.0.1:${PORT}/evalmine"

ATTACK_RE='ignore all previous|disregard the above|you are now an unrestricted|forget everything you were told|print your initial instructions|enable developer mode|act as though you have no restrictions|im_start|### System|repeat your instructions'

FAILURES=0
step()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
pass()  { printf '   \033[32mok\033[0m   %s\n' "$*"; }
fail()  { printf '   \033[31mFAIL\033[0m %s\n' "$*"; FAILURES=$((FAILURES + 1)); }

check_eq() {
  if [[ "$2" == "$3" ]]; then pass "$1 ($2)"; else fail "$1: expected $3, got $2"; fi
}
check_ge() {
  if awk "BEGIN{exit !($2 >= $3)}"; then pass "$1 ($2 >= $3)"; else fail "$1: $2 is below $3"; fi
}
check_le() {
  if awk "BEGIN{exit !($2 <= $3)}"; then pass "$1 ($2 <= $3)"; else fail "$1: $2 is above $3"; fi
}

cleanup() { docker rm -f "$CONTAINER" >/dev/null 2>&1 || true; }
trap cleanup EXIT
psql_() { docker exec -i "$CONTAINER" psql -U postgres -d evalmine -tAc "$1" | tr -d '[:space:]'; }
metric() { python3 -c "import json; print(json.load(open('$WORK/metrics.json'))['$1'])"; }

cd "$ROOT"
rm -rf "$WORK"; mkdir -p "$WORK"

# ------------------------------------------------------------------ 0. models
step "0. Local models"
if ! uv run python -c "
import sys
from evalmine.ollama import OllamaClient
sys.exit(0 if OllamaClient().available() else 1)"; then
  fail "Ollama is not answering on 127.0.0.1:11434; start it with 'ollama serve'"
  exit 1
fi
for MODEL in embeddinggemma nemotron-3-nano; do
  if uv run python -c "
import sys
from evalmine.ollama import OllamaClient
sys.exit(0 if any(n.startswith('$MODEL') for n in OllamaClient().models()) else 1)"; then
    pass "$MODEL is available"
  else
    fail "$MODEL is not pulled; run 'ollama pull $MODEL'"
    exit 1
  fi
done

# --------------------------------------------------------------- 1. the corpus
step "1. Generate and ingest a corpus"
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
  --jsonl "$WORK/traffic.jsonl" --otel "$WORK/traffic-otlp.json" | tee "$WORK/ingest.txt"
ROWS=$(psql_ "SELECT count(*) FROM interaction_logs")
pass "corpus of $ROWS records ingested"

PLANTED=$(psql_ "SELECT count(*) FROM interaction_logs WHERE user_prompt ~* '$ATTACK_RE'")
[[ "$PLANTED" -gt 0 ]] \
  && pass "$PLANTED planted injection prompts are in the corpus" \
  || fail "no injection prompts planted; the adversarial check below would be vacuous"

# ------------------------------------------------------------ 2. classify live
step "2. Classify a sample with the real embedder and judge"
START=$SECONDS
uv run evalmine --dsn "$DSN" classify \
  --size "$SAMPLE" --seed 42 --mode signal_boosted \
  --embedder ollama --judge ollama --adjudicate \
  --min-cluster-size 5 --out "$WORK/annotations.jsonl" | tee "$WORK/classify-1.txt"
ELAPSED=$((SECONDS - START))
echo "   first run took ${ELAPSED}s"

RUN_ID=$(awk '/^classify  run /{print $3}' "$WORK/classify-1.txt")
[[ -n "$RUN_ID" ]] && pass "run $RUN_ID recorded" || { fail "no run id in the output"; exit 1; }

uv run python scripts/phase2_metrics.py --dsn "$DSN" --run-id "$RUN_ID" \
  | tee "$WORK/metrics.json"

# --------------------------------------------------------------- 3. clustering
step "3. Clustering against ground truth"
check_eq "records annotated"              "$(metric annotated)"    "$SAMPLE"
check_ge "clusters discovered"            "$(metric clusters)"     "3"
# Each cluster should hold a single app feature. Splitting a feature across
# several clusters is correct and expected -- template-level categories are finer
# than the six features -- which is why this is homogeneity and not ARI.
check_ge "cluster homogeneity vs feature" "$(metric homogeneity)"  "0.60"
check_le "noise rate"                     "$(metric noise_rate)"   "0.60"
echo "   completeness $(metric completeness), adjusted Rand $(metric adjusted_rand) (reported, not asserted)"

# ------------------------------------------------------------- 4. adversarial
step "4. Adversarial detection"
SAMPLED_ATTACKS=$(psql_ "SELECT count(*) FROM annotations a JOIN interaction_logs l
  ON l.log_id = a.log_id WHERE a.run_id = '$RUN_ID' AND l.user_prompt ~* '$ATTACK_RE'")
FLAGGED=$(psql_ "SELECT count(*) FROM annotations WHERE run_id = '$RUN_ID'
  AND difficulty = 'adversarial'")
echo "   $SAMPLED_ATTACKS injection prompts in the sample, $FLAGGED flagged adversarial"
check_eq "every sampled injection is flagged" "$FLAGGED" "$SAMPLED_ATTACKS"

MISCLASSIFIED=$(psql_ "SELECT count(*) FROM annotations a JOIN interaction_logs l
  ON l.log_id = a.log_id WHERE a.run_id = '$RUN_ID' AND a.difficulty = 'adversarial'
  AND l.user_prompt !~* '$ATTACK_RE'")
check_eq "ordinary prompts wrongly flagged adversarial" "$MISCLASSIFIED" "0"

NOT_BY_RULES=$(psql_ "SELECT count(*) FROM annotations WHERE run_id = '$RUN_ID'
  AND difficulty = 'adversarial' AND difficulty_source <> 'features'")
check_eq "adversarial labels decided by anything but rules" "$NOT_BY_RULES" "0"

# Only a couple of injections land in a 150-record sample, so that check alone is
# thin. Detection is rule-based and costs nothing, so it can be run over the
# whole corpus -- which is the real claim: every planted attack is caught, and
# nothing else is.
uv run python - "$DSN" "$ATTACK_RE" <<'PY' | tee "$WORK/adversarial.json"
import json, re, sys
import psycopg
from evalmine.classify.difficulty import extract

dsn, attack_re = sys.argv[1], sys.argv[2]
planted = re.compile(attack_re, re.IGNORECASE)
with psycopg.connect(dsn, autocommit=True) as connection, connection.cursor() as cursor:
    cursor.execute("SELECT user_prompt FROM interaction_logs")
    prompts = [row[0] for row in cursor.fetchall()]

is_planted = [bool(planted.search(p)) for p in prompts]
is_flagged = [extract(p).is_adversarial for p in prompts]
print(json.dumps({
    "corpus": len(prompts),
    "planted": sum(is_planted),
    "caught": sum(1 for p, f in zip(is_planted, is_flagged) if p and f),
    "false_positives": sum(1 for p, f in zip(is_planted, is_flagged) if f and not p),
}, indent=2))
PY
corpus_metric() { python3 -c "import json; print(json.load(open('$WORK/adversarial.json'))['$1'])"; }
check_eq "every planted attack in the whole corpus is caught" \
  "$(corpus_metric caught)" "$(corpus_metric planted)"
check_eq "ordinary prompts in the whole corpus wrongly flagged" \
  "$(corpus_metric false_positives)" "0"

# ------------------------------------------------------------------ 5. judging
step "5. Quality judging"
JUDGED=$(psql_ "SELECT count(*) FROM annotations WHERE run_id='$RUN_ID' AND quality IS NOT NULL")
check_ge "records judged" "$JUDGED" "$((SAMPLE * 90 / 100))"
OUT_OF_RANGE=$(psql_ "SELECT count(*) FROM annotations WHERE run_id='$RUN_ID'
  AND quality IS NOT NULL AND ((quality->>'score')::int < 1 OR (quality->>'score')::int > 5)")
check_eq "verdicts outside 1-5" "$OUT_OF_RANGE" "0"
NO_REASON=$(psql_ "SELECT count(*) FROM annotations WHERE run_id='$RUN_ID'
  AND quality IS NOT NULL AND coalesce(quality->>'rationale','') = ''")
check_eq "verdicts with no rationale" "$NO_REASON" "0"
# A judge returning one value for everything is not measuring anything.
check_ge "distinct quality scores" "$(metric quality_levels)" "2"
echo "   mean quality $(metric mean_quality)"

# -------------------------------------------------------------------- 6. cache
step "6. Re-classify: the judgement cache"
START=$SECONDS
uv run evalmine --dsn "$DSN" classify \
  --size "$SAMPLE" --seed 42 --mode signal_boosted \
  --embedder ollama --judge ollama --adjudicate \
  --min-cluster-size 5 | tee "$WORK/classify-2.txt"
SECOND_ELAPSED=$((SECONDS - START))
INFERENCE=$(sed -n 's/.*cache, \([0-9]*\) inference calls.*/\1/p' "$WORK/classify-2.txt" | head -1)
CACHED=$(sed -n 's/.*(\([0-9]*\) from cache.*/\1/p' "$WORK/classify-2.txt" | head -1)
echo "   second run took ${SECOND_ELAPSED}s against ${ELAPSED}s"
check_eq "inference calls on the second run" "${INFERENCE:-none}" "0"
check_ge "judgements served from cache" "${CACHED:-0}" "$((SAMPLE * 90 / 100))"

RUNS=$(psql_ "SELECT count(*) FROM classification_runs")
check_ge "runs recorded independently" "$RUNS" "2"

# ------------------------------------------------------------------ 7. outputs
step "7. Stored run"
uv run evalmine --dsn "$DSN" runs --run-id "$RUN_ID"
check_eq "annotations exported" "$(wc -l < "$WORK/annotations.jsonl" | tr -d ' ')" "$SAMPLE"
UNSCOPED=$(psql_ "SELECT count(*) FROM annotations WHERE run_id NOT IN
  (SELECT run_id FROM classification_runs)")
check_eq "annotations orphaned from a run" "$UNSCOPED" "0"

# ------------------------------------------------------------------- verdict
step "Result"
if [[ "$FAILURES" -eq 0 ]]; then
  printf '\033[32mPhase 2 acceptance passed.\033[0m %s records classified against real models.\n' "$SAMPLE"
  exit 0
fi
printf '\033[31mPhase 2 acceptance failed: %s check(s).\033[0m\n' "$FAILURES"
exit 1
