#!/usr/bin/env bash
#
# Prepares a database for the demo recording, and leaves it running.
#
# Everything shown on camera is real output from this database. What is done
# here rather than on camera is only the slow part: labelling 25 cases with a
# local 9B model takes about thirteen minutes, which does not fit in a
# four-minute recording. The commands in DEMO_RUNBOOK.md all return in under a
# second against what this builds.
#
# Idempotent: every stage deduplicates, so running it twice changes nothing.

set -euo pipefail

CONTAINER="${EVALMINE_DEMO_CONTAINER:-evalmine-demo-pg}"
PORT="${EVALMINE_DEMO_PORT:-55432}"
COUNT="${EVALMINE_DEMO_COUNT:-4000}"
CLASSIFY="${EVALMINE_DEMO_CLASSIFY:-150}"
LABEL="${EVALMINE_DEMO_LABEL:-30}"
SEED="${EVALMINE_DEMO_SEED:-20260804}"
TARGET_A="${EVALMINE_DEMO_TARGET_A:-nemotron-3-nano:4b}"
TARGET_B="${EVALMINE_DEMO_TARGET_B:-phi4-mini}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$ROOT/var/demo"
export EVALMINE_POSTGRES_DSN="postgresql://postgres:evalmine@127.0.0.1:${PORT}/evalmine"

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
cd "$ROOT"
mkdir -p "$WORK"

step "1. PostgreSQL"
if [ -n "$(docker ps -q --filter name="^${CONTAINER}$")" ]; then
  echo "   already running on 127.0.0.1:${PORT}"
else
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  docker run -d --name "$CONTAINER" \
    -e POSTGRES_PASSWORD=evalmine -e POSTGRES_DB=evalmine \
    -p "127.0.0.1:${PORT}:5432" postgres:16 >/dev/null
  DEADLINE=$((SECONDS + 60))
  until docker exec "$CONTAINER" pg_isready -h 127.0.0.1 -U postgres -d evalmine >/dev/null 2>&1; do
    [[ "$SECONDS" -lt "$DEADLINE" ]] || { echo "postgres did not start"; exit 1; }
    sleep 0.3
  done
  echo "   started on 127.0.0.1:${PORT}"
fi
uv run evalmine migrate >/dev/null

step "2. Simulated production traffic"
uv run evalmine generate --count "$COUNT" --seed "$SEED" --days 14 --out "$WORK"

step "3. Ingest"
uv run evalmine ingest --jsonl "$WORK/traffic.jsonl" --otel "$WORK/traffic-otlp.json"

step "4. Classify (real embeddings, real judge)"
uv run evalmine classify --size "$CLASSIFY" --seed 42 \
  --embedder ollama --judge ollama --adjudicate --min-cluster-size 5

step "5. Label into eval cases (this is the slow one)"
uv run evalmine label --limit "$LABEL" --runs 3 \
  --labeler ollama --golden ollama --embedder ollama

step "6. Three eval runs, so both comparisons exist to show"
# A against B is the cross-model diff; A against A proves the harness measures
# the model rather than its own noise. The demo shows both, in that order.
uv run evalmine eval --target "ollama:$TARGET_A"
uv run evalmine eval --target "ollama:$TARGET_B"
uv run evalmine eval --target "ollama:$TARGET_A"

step "7. The run ids the runbook refers to"
docker exec -i "$CONTAINER" psql -U postgres -d evalmine -tAc \
  "SELECT run_id || '  ' || target FROM eval_runs ORDER BY created_at" | sed 's/^/   /' \
  | tee "$WORK/runs.txt"

step "Ready"
cat <<INFO
The database is up and populated. Nothing below is pre-recorded.

  export EVALMINE_POSTGRES_DSN="$EVALMINE_POSTGRES_DSN"

Then follow docs/DEMO_RUNBOOK.md. To bring up the dashboard:

  uv run --extra dashboard streamlit run evalmine/curation/app.py

To tear everything down:

  docker rm -f $CONTAINER
INFO
