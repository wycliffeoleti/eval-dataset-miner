# Phase 5 evidence — the curation dashboard

**Exit criterion:** `uv run pytest tests/phase5 -q` exits 0 **and**
`bash scripts/acceptance_phase5.sh` exits 0. **Both met.**

```
 956 passed, 92 skipped        # whole project, no services at all
1048 passed                    # with PostgreSQL and Ollama reachable
  67 passed,  6 skipped        # tests/phase5 alone, no services
```

21 of the Phase 5 tests drive the **real Streamlit app** through
`streamlit.testing.v1.AppTest` — clicking buttons, setting inputs, asserting on
rendered state — with no browser and no service. The layer a reviewer actually
touches is not the layer without tests.

## Guide requirements

| Guide requirement (Phase 5) | Where | Evidence |
|---|---|---|
| Browse test cases by category, difficulty and quality | `service.explore`, explorer tab | Status, difficulty, cluster and minimum-quality filters |
| View the full interaction: prompt, response, labels | dashboard queue + explorer | Prompt, reference or rubric, labels, assertions, provenance |
| Approve, edit or reject auto-generated labels | `CurationService` | All three verified against the database below |
| Add manual annotations or notes | `annotate`, note field | Notes attach to every action; an annotation alone does not resolve |
| Low-confidence auto-labels land in a review queue | Phase 3 → `service.queue` | 10 of 25 cases queued by the nightly run |
| Show the candidate case and its auto labels with confidence | queue tab | `confidence 0.67 from 3 runs (scores: 5, 4, 2)` |
| Show similar existing test cases for context | `service.similar_to` | 8 of the queued cases had neighbours to compare against |
| Quick actions: approve as-is, edit labels, reject | queue tab buttons | Four buttons per case; 28 rendered in the live run |
| Track reviewer throughput | `agreement.throughput` | Per reviewer: counts, actions, median time in queue |
| Track inter-annotator agreement | `agreement.agreement` | Raw 0.67, Cohen's κ 0.50 on real overlapping reviews |
| Docker Compose: store, pipeline, labeling, eval runner, dashboard | `compose.yaml` | `postgres`, `migrate`, `nightly`, `dashboard`; both images build |
| Nightly job: sample, classify, auto-label, deduplicate, add | `pipeline/nightly.py` | Run twice below |

## Acceptance run

`bash scripts/acceptance_phase5.sh` — real PostgreSQL 16 and real local models. Exit 0.

### The nightly job, run twice

```
nightly (seed 20260804)
  ingested 2393 new (107 already seen) | classified 100 | labelled 25 new (0 already done)
  | dataset 25 (10 awaiting review)

nightly (seed 20260804)
  ingested 0 new (2500 already seen) | classified 100 | labelled 0 new (25 already done)
  | dataset 25 (10 awaiting review)
```

Every stage idempotent: the second night ingests nothing, labels nothing, and leaves the
dataset at 25. That is what makes running it every night safe, and it is checked rather
than assumed.

The 107 duplicates on the *first* run are the generator's deliberate share of byte-identical
greetings — deduplication doing its job on fresh traffic, not only on a re-run.

The job is executed directly rather than scheduled. An acceptance run cannot verify a cron
entry without waiting for the clock; it can verify the thing cron would run, so it does.
`docs/SCHEDULING.md` carries the cron, systemd-timer and Compose forms.

### Curation, checked against the database

```
   ok   the approved case is accepted (accepted)
   ok   the rejected case is rejected (rejected)
   ok   the edited case carries the human's quality (2)
   ok   the edited case carries the human's behaviour (should_clarify)
   ok   unattributed reviews (0)
   ok   reviews recorded (6 >= 6)
   ok   the edit recorded what it changed (1)
   ok   similar cases offered as context (8 >= 1)
   ok   queue entries resolved by the decisions (3 >= 3)
```

The human's edit reaches the stored case — quality 4 became 2, behaviour became
`should_clarify` — and the review row holds both sides of the change. Zero unattributed
reviews is enforced three times over: `Review` refuses to construct without a reviewer, the
SQL has `CHECK (reviewer <> '')`, and the dashboard disables every action button until a
name is entered.

### A rejected case leaves the dataset

```
   ok   the rejected case appears in the eval run (0)
   ok   the approved case appears in the eval run (1)
```

No change to the eval runner was needed for this: it already evaluates only `accepted`
cases, so rejection removes a case from every future run by construction rather than by a
filter someone has to remember.

### Inter-annotator agreement

```
   raw agreement 0.6666666666666666, Cohen's kappa 0.5
   ok   cases judged by both reviewers (3 >= 2)
   ok   kappa (0.5) is at or below raw agreement (0.667), as chance correction requires
   ok   reviewers with recorded throughput (2 >= 2)
```

This is the number the metric exists for, on real overlapping reviews: two reviewers agreed
on two of three cases, which reads as 67% — and κ says half of that agreement is what chance
would have produced anyway. Reporting only the percentage would have made them look more
aligned than they are.

When two reviewers show no variance at all — both approving everything — κ is **undefined**
rather than 1.0, and the report says why. A perfect score there would be the same false
comfort in a different costume; the dashboard prints the explanation instead of the number.

### The dashboard

```
   ok   the dashboard raised no exception (none)
   ok   the dashboard renders three tabs (3)
   ok   the dashboard renders action buttons (28 >= 1)
```

Booted headlessly against the real PostgreSQL dataset. The unit suite goes further and
clicks: approving through the UI changes the stored case, a typed note reaches the recorded
review, and the buttons are disabled until a reviewer names themselves.

## Notable behaviour asserted

- **An annotation does not resolve.** Leaving a comment is not deciding, and treating it as
  one would empty the queue with nothing settled.
- **Nothing is decided anonymously** — enforced in the type, in SQL, and in the UI.
- **Reviews are append-only.** An edit updates the case *and* records before and after,
  because agreement needs each reviewer's own judgement rather than the merged result.
- **A reviewer who changes their mind counts once**, by their latest verdict.
- **A case is never its own neighbour**, and neighbours are distinct — the context list
  peels off each match rather than returning the closest one repeatedly.
- **`update` is a separate verb from `add`.** Curation is the one place a stored case is
  meant to change; everywhere else keeps first-write-wins.

## What this does not show

- **One human, two names.** `ada` and `grace` are reviewer identities in an acceptance
  script, not two people. The multi-reviewer path and the agreement maths are real and
  exercised; the *reviewers* are not, so the κ figure demonstrates the metric rather than
  measuring a team.
- **Three overlapping cases.** Enough to compute κ, nowhere near enough for the number to
  be stable.
- **The schedule itself is untested.** Cron and systemd units are documented and unrun; what
  is verified is the job they invoke.
- **The dashboard is unauthenticated**, which is why Compose binds it to loopback. It can
  reject test cases, and anyone who can reach it can do so as any name they type.
