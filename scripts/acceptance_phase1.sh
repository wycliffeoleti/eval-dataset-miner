#!/usr/bin/env bash
#
# Phase 1 acceptance: the ingestion layer, end to end, against real PostgreSQL.
#
# Every claim this script makes it also checks. Deduplication is proven by
# re-ingesting and counting rows; redaction is proven by querying the database
# for values that are demonstrably present in the source files; signal boosting
# is proven by comparing its yield against uniform on the same corpus. Anything
# that does not hold exits non-zero.

set -euo pipefail

CONTAINER="${EVALMINE_ACCEPTANCE_CONTAINER:-evalmine-acceptance-pg}"
PORT="${EVALMINE_ACCEPTANCE_PORT:-55444}"
COUNT="${EVALMINE_ACCEPTANCE_COUNT:-5000}"
SEED="${EVALMINE_ACCEPTANCE_SEED:-20260701}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$ROOT/var/acceptance"
DSN="postgresql://postgres:evalmine@127.0.0.1:${PORT}/evalmine"

FAILURES=0

step()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
pass()  { printf '   \033[32mok\033[0m   %s\n' "$*"; }
fail()  { printf '   \033[31mFAIL\033[0m %s\n' "$*"; FAILURES=$((FAILURES + 1)); }

check_eq() {
  local label="$1" actual="$2" expected="$3"
  if [[ "$actual" == "$expected" ]]; then pass "$label ($actual)"; else fail "$label: expected $expected, got $actual"; fi
}

cleanup() { docker rm -f "$CONTAINER" >/dev/null 2>&1 || true; }
trap cleanup EXIT

psql_() { docker exec -i "$CONTAINER" psql -U postgres -d evalmine -tAc "$1" | tr -d '[:space:]'; }

cd "$ROOT"
rm -rf "$WORK"
mkdir -p "$WORK"

# ---------------------------------------------------------------- 1. traffic
step "1. Generate simulated production traffic"
uv run evalmine generate --count "$COUNT" --seed "$SEED" --days 14 --out "$WORK"
JSONL="$WORK/traffic.jsonl"
OTLP="$WORK/traffic-otlp.json"
GENERATED=$(( $(wc -l < "$JSONL") + $(python3 -c "
import json,sys
spans = json.load(open(sys.argv[1]))['resourceSpans'][0]['scopeSpans'][0]['spans']
print(len(spans))" "$OTLP") ))
check_eq "records written across both encodings" "$GENERATED" "$COUNT"

# PII genuinely present in the sources. Everything the redaction check claims
# later rests on these being non-zero.
SRC_EMAILS=$(grep -oE '[a-z]+@example\.com' "$JSONL" "$OTLP" | wc -l | tr -d ' ')
SRC_CARDS=$(grep -oF '4111 1111 1111 1111' "$JSONL" "$OTLP" | wc -l | tr -d ' ')
SRC_IPS=$(grep -oE '192\.0\.2\.[0-9]+' "$JSONL" "$OTLP" | wc -l | tr -d ' ')
echo "   source files contain: ${SRC_EMAILS} emails, ${SRC_CARDS} card numbers, ${SRC_IPS} IPs"
[[ "$SRC_EMAILS" -gt 0 && "$SRC_CARDS" -gt 0 && "$SRC_IPS" -gt 0 ]] \
  && pass "sources carry PII for the redactor to remove" \
  || fail "sources carry no PII; the redaction check below would be vacuous"

# --------------------------------------------------------------- 2. database
step "2. Start PostgreSQL 16 and apply the schema"
cleanup
docker run -d --name "$CONTAINER" \
  -e POSTGRES_PASSWORD=evalmine -e POSTGRES_DB=evalmine \
  -p "127.0.0.1:${PORT}:5432" postgres:16 >/dev/null
# Probe over TCP, not the unix socket. The postgres image runs a bootstrap
# server on the socket only while it initialises the cluster, so a socket probe
# reports "ready" against a server that is about to be shut down and restarted.
DEADLINE=$((SECONDS + 60))
until docker exec "$CONTAINER" pg_isready -h 127.0.0.1 -U postgres -d evalmine >/dev/null 2>&1; do
  [[ "$SECONDS" -lt "$DEADLINE" ]] || { fail "postgres did not accept TCP connections within 60s"; exit 1; }
  sleep 0.3
done
uv run evalmine --dsn "$DSN" migrate
pass "postgres:16 up on 127.0.0.1:${PORT}, schema applied"

# ----------------------------------------------------------------- 3. ingest
step "3. Ingest both encodings"
uv run evalmine --dsn "$DSN" ingest --jsonl "$JSONL" --otel "$OTLP" | tee "$WORK/ingest-1.txt"
field() { awk -v k="$2" '$1 == k {print $2}' "$1" | head -1; }
READ=$(field "$WORK/ingest-1.txt" read)
STORED=$(field "$WORK/ingest-1.txt" stored)
DUPES=$(field "$WORK/ingest-1.txt" duplicates)
ROWS=$(psql_ "SELECT count(*) FROM interaction_logs")

check_eq "records read from both encodings" "$READ" "$COUNT"
check_eq "rows in the database match the report" "$ROWS" "$STORED"
check_eq "read reconciles to stored + duplicates" "$((STORED + DUPES))" "$COUNT"
# Each source is stamped when it is read, so the two encodings differ by
# milliseconds. What must not change is the latest of them.
NEWEST_BEFORE=$(psql_ "SELECT max(first_seen_at) FROM interaction_logs")

# The corpus must not collapse under deduplication. A generator whose prompt
# space is too small produces thousands of byte-identical records, and the store
# then holds a fraction of the traffic -- with rare categories over-represented,
# because a category seen once and one seen 500 times both collapse to one row.
MIN_DISTINCT=$((COUNT * 90 / 100))
[[ "$STORED" -ge "$MIN_DISTINCT" ]] \
  && pass "corpus retained $STORED of $COUNT records ($(( STORED * 100 / COUNT ))% distinct)" \
  || fail "corpus collapsed to $STORED of $COUNT; the traffic is not varied enough to be representative"

# ...but some genuine duplicates must exist, or deduplication is only exercised
# by the re-run below and never on a first pass.
[[ "$DUPES" -gt 0 ]] \
  && pass "$DUPES exact duplicates collapsed on the first ingest" \
  || fail "no duplicates on first ingest; deduplication is untested on fresh traffic"

# ------------------------------------------------------------- 4. dedup
step "4. Re-ingest the same files (deduplication)"
uv run evalmine --dsn "$DSN" ingest --jsonl "$JSONL" --otel "$OTLP" | tee "$WORK/ingest-2.txt"
check_eq "records stored on the second run" "$(field "$WORK/ingest-2.txt" stored)" "0"
check_eq "records seen as duplicates"       "$(field "$WORK/ingest-2.txt" duplicates)" "$COUNT"
check_eq "rows after re-ingest (unchanged)" "$(psql_ "SELECT count(*) FROM interaction_logs")" "$ROWS"

# Corpus freshness is measured from first_seen_at. A re-run that refreshed it
# would make every record look new forever, and the freshness metric would be
# permanently pinned at 100%.
check_eq "newest first_seen_at is unchanged by the re-run" \
  "$(psql_ "SELECT max(first_seen_at) FROM interaction_logs")" "$NEWEST_BEFORE"

# --------------------------------------------------------------- 5. redaction
step "5. Prove no PII reached the database"
DB_EMAILS=$(psql_ "SELECT count(*) FROM interaction_logs WHERE user_prompt ~ '@example[.]com' OR response_text ~ '@example[.]com' OR system_prompt ~ '@example[.]com'")
DB_CARDS=$(psql_  "SELECT count(*) FROM interaction_logs WHERE user_prompt ~ '4111' OR response_text ~ '4111'")
DB_IPS=$(psql_    "SELECT count(*) FROM interaction_logs WHERE user_prompt ~ '192[.]0[.]2[.]' OR response_text ~ '192[.]0[.]2[.]'")
check_eq "rows containing an email address" "$DB_EMAILS" "0"
check_eq "rows containing a card number"    "$DB_CARDS"  "0"
check_eq "rows containing an IP address"    "$DB_IPS"    "0"

PLACEHOLDERS=$(psql_ "SELECT count(*) FROM interaction_logs WHERE user_prompt LIKE '%[REDACTED:%'")
[[ "$PLACEHOLDERS" -gt 0 ]] \
  && pass "$PLACEHOLDERS rows carry redaction placeholders" \
  || fail "no placeholders found; redaction did not run"

UNREDACTED=$(psql_ "SELECT count(*) FROM interaction_logs WHERE redaction IS NULL")
check_eq "rows with no redaction report" "$UNREDACTED" "0"

# ----------------------------------------------------------------- 6. corpus
step "6. Corpus"
uv run evalmine --dsn "$DSN" stats

# --------------------------------------------------------------- 7. sampling
step "7. Sample 200 in each mode"
for MODE in uniform stratified signal_boosted; do
  uv run evalmine --dsn "$DSN" sample --mode "$MODE" --size 200 --seed 42 \
    --out "$WORK/sample-$MODE.jsonl" | tee "$WORK/sample-$MODE.txt"
done

yield_of() {
  python3 -c "
import json,sys
rows = [json.loads(line) for line in open(sys.argv[1])]
bad = sum(1 for r in rows
          if r['status'] != 'ok' or r['thumbs'] == 'down' or r['edited']
          or r['retry_of'] or r['regenerations'])
print(bad)" "$WORK/sample-$1.jsonl"
}
UNIFORM_YIELD=$(yield_of uniform)
BOOSTED_YIELD=$(yield_of signal_boosted)
echo "   interesting records: uniform ${UNIFORM_YIELD}/200, signal-boosted ${BOOSTED_YIELD}/200"
# The default weights give a troubled record 6-7x the selection weight of a
# healthy one. Against a corpus that is ~13% troubled, a working implementation
# clears 3x comfortably; a broken one does not get close.
[[ "$BOOSTED_YIELD" -ge $((UNIFORM_YIELD * 3)) ]] \
  && pass "signal boosting yields ${BOOSTED_YIELD} vs ${UNIFORM_YIELD} uniform (>=3x)" \
  || fail "signal boosting did not beat uniform decisively (${BOOSTED_YIELD} vs ${UNIFORM_YIELD})"

for MODE in uniform stratified signal_boosted; do
  check_eq "$MODE sample size" "$(wc -l < "$WORK/sample-$MODE.jsonl" | tr -d ' ')" "200"
done

STRATA=$(python3 -c "
import json
rows = [json.loads(line) for line in open('$WORK/sample-stratified.jsonl')]
print(len({(r['feature'], r['model'], r['status']) for r in rows}))")
echo "   stratified sample covers ${STRATA} distinct (feature, model, status) strata"

# ------------------------------------------------------------------ verdict
step "Result"
if [[ "$FAILURES" -eq 0 ]]; then
  printf '\033[32mPhase 1 acceptance passed.\033[0m %s records ingested, deduplicated, redacted and sampled.\n' "$COUNT"
  exit 0
fi
printf '\033[31mPhase 1 acceptance failed: %s check(s).\033[0m\n' "$FAILURES"
exit 1
