#!/usr/bin/env bash
#
# Phase 5 acceptance: curation and scheduling, end to end, against real
# PostgreSQL and real local models.
#
# The nightly job is executed directly rather than scheduled, because an
# acceptance run cannot verify a cron entry without waiting for the clock. What
# it can verify is the thing cron would run -- so it does, twice, to prove the
# second night adds nothing.

set -euo pipefail

CONTAINER="${EVALMINE_ACCEPTANCE_CONTAINER:-evalmine-acceptance5-pg}"
PORT="${EVALMINE_ACCEPTANCE_PORT:-55448}"
COUNT="${EVALMINE_ACCEPTANCE_COUNT:-2500}"
SAMPLE="${EVALMINE_ACCEPTANCE_SAMPLE:-100}"
LABEL="${EVALMINE_ACCEPTANCE_LABEL:-25}"
SEED="${EVALMINE_ACCEPTANCE_SEED:-20260804}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$ROOT/var/acceptance5"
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

# --------------------------------------------------------- 1. the nightly job
step "1. The nightly job, run directly"
uv run evalmine generate --count "$COUNT" --seed "$SEED" --days 14 --out "$WORK" >/dev/null
cleanup
docker run -d --name "$CONTAINER" -e POSTGRES_PASSWORD=evalmine -e POSTGRES_DB=evalmine \
  -p "127.0.0.1:${PORT}:5432" postgres:16 >/dev/null
DEADLINE=$((SECONDS + 60))
until docker exec "$CONTAINER" pg_isready -h 127.0.0.1 -U postgres -d evalmine >/dev/null 2>&1; do
  [[ "$SECONDS" -lt "$DEADLINE" ]] || { fail "postgres did not start within 60s"; exit 1; }
  sleep 0.3
done

uv run python -m evalmine.pipeline.nightly --dsn "$DSN" \
  --jsonl "$WORK/traffic.jsonl" --otel "$WORK/traffic-otlp.json" \
  --sample-size "$SAMPLE" --label-limit "$LABEL" --seed "$SEED" --min-cluster-size 5 \
  | tee "$WORK/nightly-1.txt"

LOGS=$(psql_ "SELECT count(*) FROM interaction_logs")
CASES_1=$(psql_ "SELECT count(*) FROM eval_cases")
check_ge "logs ingested by the nightly run" "$LOGS" "1"
check_ge "eval cases produced by the nightly run" "$CASES_1" "1"

step "2. A second night adds nothing"
uv run python -m evalmine.pipeline.nightly --dsn "$DSN" \
  --jsonl "$WORK/traffic.jsonl" --otel "$WORK/traffic-otlp.json" \
  --sample-size "$SAMPLE" --label-limit "$LABEL" --seed "$SEED" --min-cluster-size 5 \
  | tee "$WORK/nightly-2.txt"
CASES_2=$(psql_ "SELECT count(*) FROM eval_cases")
check_eq "eval cases after a second identical night" "$CASES_2" "$CASES_1"
check_eq "logs after a second identical night" "$(psql_ "SELECT count(*) FROM interaction_logs")" "$LOGS"
grep -q "already seen" "$WORK/nightly-2.txt" \
  && pass "the second run reports what it had already seen" \
  || fail "the second run does not report duplicates"

# ------------------------------------------------------------- 3. curation
step "3. Curation: approve, edit, reject"
QUEUED=$(psql_ "SELECT count(*) FROM review_queue WHERE NOT resolved")
check_ge "cases awaiting review" "$QUEUED" "1"

uv run python - "$DSN" <<'PY' | tee "$WORK/curation.txt"
import sys
from evalmine.curation.models import EditRequest
from evalmine.curation.service import CurationService
from evalmine.labeling.models import ExpectedBehaviour
from evalmine.store.evalcases_postgres import PostgresEvalCaseRepository
from evalmine.store.reviews_postgres import PostgresReviewRepository

dsn = sys.argv[1]
cases = PostgresEvalCaseRepository(dsn)
reviews = PostgresReviewRepository(dsn)
service = CurationService(cases, reviews, embedder_name="ollama/embeddinggemma")

queue = service.queue(limit=12)
print(f"queued {len(queue)}")
print(f"with_context {sum(1 for entry in queue if entry.similar)}")

# One of each action, by a named reviewer.
if len(queue) >= 3:
    service.approve(queue[0].case.case_id, reviewer="ada", note="reads correctly")
    service.edit(
        queue[1].case.case_id, reviewer="ada",
        change=EditRequest(expected_quality=2, expected_behaviour=ExpectedBehaviour.CLARIFY),
        note="the question is ambiguous",
    )
    service.reject(queue[2].case.case_id, reviewer="ada", note="off topic")
    print(f"approved {queue[0].case.case_id}")
    print(f"edited {queue[1].case.case_id}")
    print(f"rejected {queue[2].case.case_id}")

# A second reviewer, overlapping deliberately so agreement is measurable.
remaining = service.queue(limit=12)
overlap = [queue[0].case.case_id, queue[1].case.case_id, queue[2].case.case_id]
for position, case_id in enumerate(overlap):
    if position == 0:
        service.approve(case_id, reviewer="grace", note="agree")
    else:
        service.reject(case_id, reviewer="grace", note="disagree")
print(f"overlap {len(overlap)}")

report = service.agreement("ada", "grace")
print(f"raw_agreement {report.raw_agreement}")
print(f"cohen_kappa {report.cohen_kappa}")
print(f"kappa_note {report.kappa_note}")
for row in service.throughput():
    print(f"throughput {row.reviewer} {row.reviews} {row.resolved}")
PY

metric() { sed -n "s/^$1 //p" "$WORK/curation.txt" | head -1; }

APPROVED=$(metric approved); EDITED=$(metric edited); REJECTED=$(metric rejected)
check_eq "the approved case is accepted" \
  "$(psql_ "SELECT status FROM eval_cases WHERE case_id='$APPROVED'")" "accepted"
check_eq "the rejected case is rejected" \
  "$(psql_ "SELECT status FROM eval_cases WHERE case_id='$REJECTED'")" "rejected"
check_eq "the edited case carries the human's quality" \
  "$(psql_ "SELECT expected_quality FROM eval_cases WHERE case_id='$EDITED'")" "2"
check_eq "the edited case carries the human's behaviour" \
  "$(psql_ "SELECT expected_behaviour FROM eval_cases WHERE case_id='$EDITED'")" "should_clarify"

# Every decision is attributed. A dataset where nobody can tell who approved
# what is not auditable, which is the whole reason the queue exists.
ANON=$(psql_ "SELECT count(*) FROM reviews WHERE coalesce(reviewer,'') = ''")
check_eq "unattributed reviews" "$ANON" "0"
check_ge "reviews recorded" "$(psql_ "SELECT count(*) FROM reviews")" "6"
check_eq "the edit recorded what it changed" \
  "$(psql_ "SELECT count(*) FROM reviews WHERE action='edit'
     AND label_before IS NOT NULL AND label_after IS NOT NULL")" "1"
check_ge "similar cases offered as context" "$(metric with_context)" "1"

RESOLVED=$(psql_ "SELECT count(*) FROM review_queue WHERE resolved")
check_ge "queue entries resolved by the decisions" "$RESOLVED" "3"

# ------------------------------------------------- 4. rejected leaves the set
step "4. A rejected case stops being evaluated"
uv run evalmine --dsn "$DSN" eval --target fixture:good > "$WORK/eval.txt"
EVAL_RUN=$(awk '/^eval  run /{print $3}' "$WORK/eval.txt" | head -1)
check_eq "the rejected case appears in the eval run" \
  "$(psql_ "SELECT count(*) FROM eval_results WHERE run_id='$EVAL_RUN' AND case_id='$REJECTED'")" "0"
check_eq "the approved case appears in the eval run" \
  "$(psql_ "SELECT count(*) FROM eval_results WHERE run_id='$EVAL_RUN' AND case_id='$APPROVED'")" "1"

# ------------------------------------------------------------ 5. agreement
step "5. Inter-annotator agreement"
RAW=$(metric raw_agreement); KAPPA=$(metric cohen_kappa)
echo "   raw agreement ${RAW}, Cohen's kappa ${KAPPA}"
check_ge "cases judged by both reviewers" "$(metric overlap)" "2"
if [[ "$KAPPA" == "None" ]]; then
  # Undefined is a legitimate outcome and must be explained, never shown as 1.0.
  grep -q "^kappa_note .*undefined" "$WORK/curation.txt" \
    && pass "kappa is undefined and says why" \
    || fail "kappa is undefined with no explanation"
else
  awk "BEGIN{exit !($KAPPA <= $RAW)}" \
    && pass "kappa ($KAPPA) is at or below raw agreement ($RAW), as chance correction requires" \
    || fail "kappa ($KAPPA) exceeds raw agreement ($RAW), which cannot happen"
fi
check_ge "reviewers with recorded throughput" \
  "$(grep -c '^throughput ' "$WORK/curation.txt")" "2"

# ------------------------------------------------------------ 6. dashboard
step "6. The dashboard boots and renders the queue"
uv run python - "$DSN" <<'PY' | tee "$WORK/dashboard.txt"
import sys
from streamlit.testing.v1 import AppTest
from evalmine.curation.app import REVIEWER_KEY, SERVICE_KEY
from evalmine.curation.service import CurationService
from evalmine.store.evalcases_postgres import PostgresEvalCaseRepository
from evalmine.store.reviews_postgres import PostgresReviewRepository

dsn = sys.argv[1]
service = CurationService(
    PostgresEvalCaseRepository(dsn), PostgresReviewRepository(dsn),
    embedder_name="ollama/embeddinggemma",
)
at = AppTest.from_file("evalmine/curation/app.py", default_timeout=60)
at.session_state[SERVICE_KEY] = service
at.session_state[REVIEWER_KEY] = "wycliffe"
at.run()
print(f"exception {at.exception!r}" if at.exception else "exception none")
print(f"tabs {len(at.tabs)}")
print(f"buttons {len(at.button)}")
print(f"markdown_blocks {len(at.markdown)}")
PY
check_eq "the dashboard raised no exception" "$(sed -n 's/^exception //p' "$WORK/dashboard.txt")" "none"
check_eq "the dashboard renders three tabs" "$(sed -n 's/^tabs //p' "$WORK/dashboard.txt")" "3"
check_ge "the dashboard renders action buttons" \
  "$(sed -n 's/^buttons //p' "$WORK/dashboard.txt")" "1"

# ------------------------------------------------------------------- verdict
step "Result"
if [[ "$FAILURES" -eq 0 ]]; then
  printf '\033[32mPhase 5 acceptance passed.\033[0m Nightly run, curation and dashboard verified.\n'
  exit 0
fi
printf '\033[31mPhase 5 acceptance failed: %s check(s).\033[0m\n' "$FAILURES"
exit 1
