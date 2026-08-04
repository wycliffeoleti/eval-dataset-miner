"""The curation dashboard.

A rendering shell. Every decision lives in :class:`CurationService`, which is
tested directly; this file reads state and draws it, so the layer a reviewer
actually touches has no logic hiding in a callback.

The service is taken from ``st.session_state`` when one is already there, which
is how ``streamlit.testing.v1.AppTest`` injects an in-memory store and drives the
real app headlessly. Otherwise it is built from ``EVALMINE_POSTGRES_DSN``.

Run it with:

    uv run --extra dashboard streamlit run evalmine/curation/app.py
"""

from __future__ import annotations

import os

import streamlit as st

from evalmine.classify.models import Difficulty
from evalmine.curation.models import EditRequest
from evalmine.curation.service import CurationService
from evalmine.labeling.models import CaseStatus

SERVICE_KEY = "curation_service"
REVIEWER_KEY = "reviewer"


def build_service() -> CurationService:
    """The production wiring. Tests inject a service instead of calling this."""
    from evalmine.embedding.ollama import OllamaEmbedder
    from evalmine.store.evalcases_postgres import PostgresEvalCaseRepository
    from evalmine.store.reviews_postgres import PostgresReviewRepository

    dsn = os.environ.get("EVALMINE_POSTGRES_DSN")
    if not dsn:
        raise RuntimeError("EVALMINE_POSTGRES_DSN is not set")
    return CurationService(
        PostgresEvalCaseRepository(dsn),
        PostgresReviewRepository(dsn),
        embedder_name=OllamaEmbedder().name,
    )


def service() -> CurationService:
    if SERVICE_KEY not in st.session_state:
        st.session_state[SERVICE_KEY] = build_service()
    return st.session_state[SERVICE_KEY]


def reviewer() -> str:
    return st.session_state.get(REVIEWER_KEY, "").strip()


def render_queue(curation: CurationService) -> None:
    st.header("Review queue")
    entries = curation.queue()
    if not entries:
        st.success("The queue is empty. Every case has been decided.")
        return

    st.caption(f"{len(entries)} case(s) awaiting a human")
    who = reviewer()
    if not who:
        # Nothing may be decided anonymously: a dataset where nobody can tell
        # who approved what is not auditable.
        st.warning("Enter your name in the sidebar before deciding anything.")

    for entry in entries:
        case = entry.case
        with st.expander(f"{case.case_id[:12]}…  {case.prompt[:70]}", expanded=False):
            st.markdown(f"**Why it is here:** {entry.item.reason}")
            st.markdown(
                f"**Confidence** {entry.item.confidence.value:.2f} "
                f"from {entry.item.confidence.runs} runs "
                f"(scores: {', '.join(str(s) for s in entry.item.run_scores)})"
            )
            st.markdown("**Prompt**")
            st.code(case.prompt, language=None)
            if case.golden.reference:
                st.markdown("**Reference answer**")
                st.code(case.golden.reference, language=None)
            if case.golden.rubric:
                st.markdown("**Rubric**")
                for criterion in case.golden.rubric:
                    st.markdown(f"- {criterion}")
            st.markdown(
                f"**Labels** quality {case.labels.expected_quality} · "
                f"{case.labels.expected_behaviour.value} "
                f"(decided by {case.labels.behaviour_provenance.value}) · "
                f"{case.difficulty.value}"
            )
            if case.labels.must_contain:
                st.markdown(
                    "**Must contain:** "
                    + ", ".join(f"`{a.text}`" for a in case.labels.must_contain)
                )
            if entry.similar:
                st.markdown("**Similar cases for context**")
                for other in entry.similar:
                    st.markdown(f"- {other.prompt[:80]}")

            note = st.text_input("Note", key=f"note-{case.case_id}")
            columns = st.columns(4)
            if columns[0].button("Approve", key=f"approve-{case.case_id}", disabled=not who):
                curation.approve(case.case_id, reviewer=who, note=note)
                st.rerun()
            if columns[1].button("Reject", key=f"reject-{case.case_id}", disabled=not who):
                curation.reject(case.case_id, reviewer=who, note=note)
                st.rerun()
            if columns[2].button("Lower to 2", key=f"edit-{case.case_id}", disabled=not who):
                curation.edit(
                    case.case_id, reviewer=who,
                    change=EditRequest(expected_quality=2), note=note,
                )
                st.rerun()
            if columns[3].button("Annotate", key=f"annotate-{case.case_id}",
                                 disabled=not who or not note.strip()):
                curation.annotate(case.case_id, reviewer=who, note=note)
                st.rerun()


def render_explorer(curation: CurationService) -> None:
    st.header("Dataset explorer")
    columns = st.columns(3)
    status = columns[0].selectbox(
        "Status", ["any"] + [item.value for item in CaseStatus], key="explore-status"
    )
    difficulty = columns[1].selectbox(
        "Difficulty", ["any"] + [item.value for item in Difficulty], key="explore-difficulty"
    )
    min_quality = columns[2].slider("Minimum expected quality", 1, 5, 1, key="explore-quality")

    found = curation.explore(
        status=None if status == "any" else CaseStatus(status),
        difficulty=None if difficulty == "any" else Difficulty(difficulty),
        min_quality=min_quality,
    )
    st.caption(f"{len(found)} case(s)")
    for case in found:
        with st.expander(f"{case.case_id[:12]}…  {case.prompt[:70]}"):
            st.markdown(
                f"**{case.status.value}** · quality {case.labels.expected_quality} · "
                f"{case.labels.expected_behaviour.value} · {case.difficulty.value} · "
                f"cluster {case.cluster_id}"
            )
            st.code(case.golden.reference or "\n".join(case.golden.rubric), language=None)
            history = curation.history(case.case_id)
            if history:
                st.markdown("**Review history**")
                for review in history:
                    st.markdown(
                        f"- `{review.at:%Y-%m-%d %H:%M}` **{review.reviewer}** "
                        f"{review.action.value}"
                        + (f" — {review.note}" if review.note else "")
                    )


def render_reviewers(curation: CurationService) -> None:
    st.header("Reviewers")
    rows = curation.throughput()
    if not rows:
        st.info("No reviews recorded yet.")
        return
    for row in rows:
        actions = ", ".join(f"{name} {count}" for name, count in row.by_action)
        waited = (
            f", median wait {row.median_seconds_to_review / 3600:.1f}h"
            if row.median_seconds_to_review is not None
            else ""
        )
        st.markdown(f"- **{row.reviewer}** — {row.reviews} review(s) ({actions}){waited}")

    names = curation.reviewers()
    if len(names) < 2:
        st.caption("Agreement needs two reviewers to have judged the same case.")
        return

    st.subheader("Inter-annotator agreement")
    columns = st.columns(2)
    first = columns[0].selectbox("Reviewer A", names, index=0, key="agree-a")
    second = columns[1].selectbox("Reviewer B", names, index=1, key="agree-b")
    report = curation.agreement(first, second)
    if not report.measurable:
        st.info(report.kappa_note or "No case was judged by both.")
        return
    st.markdown(f"**{report.overlapping}** case(s) judged by both")
    st.markdown(f"- raw agreement **{report.raw_agreement:.0%}**")
    if report.cohen_kappa is None:
        st.markdown(f"- Cohen's κ **undefined** — {report.kappa_note}")
    else:
        st.markdown(f"- Cohen's κ **{report.cohen_kappa:.2f}**")
        st.caption(
            "κ corrects for agreeing by chance. Two reviewers who approve almost "
            "everything agree often while agreeing on nothing informative, so the "
            "gap between these two figures is the number worth reading."
        )


def main() -> None:
    st.set_page_config(page_title="evalmine curation", layout="wide")
    st.title("evalmine — curation")
    st.sidebar.text_input("Reviewer", key=REVIEWER_KEY)
    st.sidebar.caption("Decisions are attributed. Nothing may be decided anonymously.")

    curation = service()
    queue_tab, explorer_tab, reviewers_tab = st.tabs(
        ["Review queue", "Dataset explorer", "Reviewers"]
    )
    with queue_tab:
        render_queue(curation)
    with explorer_tab:
        render_explorer(curation)
    with reviewers_tab:
        render_reviewers(curation)


# Streamlit -- and streamlit.testing.v1.AppTest -- execute this file as a
# script, so __name__ is "__main__" and the app runs. A plain `import` of the
# module for its constants does not, which is what lets the tests reach
# SERVICE_KEY without standing up a database first.
if __name__ == "__main__":
    main()
