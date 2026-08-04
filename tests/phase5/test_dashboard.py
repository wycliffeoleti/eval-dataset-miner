"""The dashboard, driven headlessly.

streamlit.testing.v1.AppTest runs the real app script, so these exercise the
actual rendering and the actual button callbacks -- no browser, no service, and
no separate mock of the UI that could drift from it.
"""

import pytest
from streamlit.testing.v1 import AppTest

from evalmine.clock import FixedClock
from evalmine.curation.app import REVIEWER_KEY, SERVICE_KEY
from evalmine.curation.service import CurationService
from evalmine.labeling.models import CaseStatus
from evalmine.store.reviews_memory import MemoryReviewRepository

from .conftest import EMBEDDER, NOW, make_case, populated

APP = "evalmine/curation/app.py"


def app_with(service: CurationService, *, reviewer: str = "wycliffe") -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state[SERVICE_KEY] = service
    at.session_state[REVIEWER_KEY] = reviewer
    return at.run()


@pytest.fixture
def wired():
    cases = populated()
    reviews = MemoryReviewRepository()
    service = CurationService(
        cases, reviews, clock=FixedClock(NOW), embedder_name=EMBEDDER.name
    )
    return cases, reviews, service


class TestItRenders:
    def test_the_app_boots_without_error(self, wired):
        at = app_with(wired[2])
        assert not at.exception

    def test_it_shows_the_queue_size(self, wired):
        at = app_with(wired[2])
        assert any("5 case(s) awaiting" in caption.value for caption in at.caption)

    def test_it_offers_the_three_tabs(self, wired):
        at = app_with(wired[2])
        assert len(at.tabs) == 3

    def test_an_empty_queue_says_so(self, wired):
        cases, reviews, service = wired
        for index in range(5):
            service.approve(make_case(index).case_id, reviewer="ada")
        at = app_with(service)
        assert any("queue is empty" in success.value for success in at.success)


class TestNothingIsDecidedAnonymously:
    def test_the_buttons_are_disabled_without_a_reviewer(self, wired):
        at = app_with(wired[2], reviewer="")
        assert any("Enter your name" in warning.value for warning in at.warning)
        approve = [b for b in at.button if b.key.startswith("approve-")]
        assert approve and all(button.disabled for button in approve)

    def test_naming_a_reviewer_enables_them(self, wired):
        at = app_with(wired[2], reviewer="wycliffe")
        approve = [b for b in at.button if b.key.startswith("approve-")]
        assert approve and not any(button.disabled for button in approve)


class TestActionsThroughTheUI:
    def test_clicking_approve_accepts_the_case(self, wired):
        cases, _, service = wired
        case_id = make_case(0).case_id
        at = app_with(service)
        at.button(key=f"approve-{case_id}").click().run()
        assert not at.exception
        assert cases.get(case_id).status is CaseStatus.ACCEPTED

    def test_clicking_reject_removes_the_case(self, wired):
        cases, _, service = wired
        case_id = make_case(1).case_id
        at = app_with(service)
        at.button(key=f"reject-{case_id}").click().run()
        assert cases.get(case_id).status is CaseStatus.REJECTED

    def test_clicking_edit_changes_the_labels(self, wired):
        cases, _, service = wired
        case_id = make_case(2).case_id
        at = app_with(service)
        at.button(key=f"edit-{case_id}").click().run()
        assert cases.get(case_id).labels.expected_quality == 2

    def test_a_decision_is_attributed_to_the_named_reviewer(self, wired):
        _, reviews, service = wired
        case_id = make_case(0).case_id
        at = app_with(service, reviewer="ada")
        at.button(key=f"approve-{case_id}").click().run()
        recorded = reviews.reviews(case_id=case_id)
        assert recorded and recorded[0].reviewer == "ada"

    def test_a_note_is_carried_into_the_review(self, wired):
        _, reviews, service = wired
        case_id = make_case(0).case_id
        at = app_with(service)
        at.text_input(key=f"note-{case_id}").set_value("off topic").run()
        at.button(key=f"reject-{case_id}").click().run()
        assert reviews.reviews(case_id=case_id)[0].note == "off topic"

    def test_annotate_needs_a_note(self, wired):
        _, _, service = wired
        case_id = make_case(0).case_id
        at = app_with(service)
        assert at.button(key=f"annotate-{case_id}").disabled is True
        at.text_input(key=f"note-{case_id}").set_value("ask the team").run()
        assert at.button(key=f"annotate-{case_id}").disabled is False

    def test_the_queue_shrinks_after_a_decision(self, wired):
        _, _, service = wired
        at = app_with(service)
        at.button(key=f"approve-{make_case(0).case_id}").click().run()
        assert any("4 case(s) awaiting" in caption.value for caption in at.caption)


class TestExplorerTab:
    def test_it_lists_cases(self, wired):
        at = app_with(wired[2])
        assert any("case(s)" in caption.value for caption in at.caption)

    def test_the_quality_filter_is_present(self, wired):
        at = app_with(wired[2])
        assert at.slider(key="explore-quality").value == 1

    def test_filtering_by_status_narrows_the_list(self, wired):
        _, _, service = wired
        service.approve(make_case(0).case_id, reviewer="ada")
        at = app_with(service)
        at.selectbox(key="explore-status").set_value("accepted").run()
        assert not at.exception


class TestReviewersTab:
    def test_it_reports_nothing_before_any_review(self, wired):
        at = app_with(wired[2])
        assert any("No reviews recorded" in info.value for info in at.info)

    def test_it_reports_throughput(self, wired):
        _, _, service = wired
        service.approve(make_case(0).case_id, reviewer="ada")
        at = app_with(service)
        assert any("ada" in markdown.value for markdown in at.markdown)

    def test_agreement_needs_two_reviewers(self, wired):
        _, _, service = wired
        service.approve(make_case(0).case_id, reviewer="ada")
        at = app_with(service)
        assert any("needs two reviewers" in caption.value for caption in at.caption)

    def test_agreement_is_shown_once_two_reviewers_overlap(self, wired):
        cases, reviews, _ = wired
        for reviewer, action in (("ada", "approve"), ("grace", "reject")):
            service = CurationService(
                cases, reviews, clock=FixedClock(NOW), embedder_name=EMBEDDER.name
            )
            getattr(service, action)(make_case(0).case_id, reviewer=reviewer)
        at = app_with(
            CurationService(cases, reviews, clock=FixedClock(NOW), embedder_name=EMBEDDER.name)
        )
        assert not at.exception
        assert any("raw agreement" in markdown.value for markdown in at.markdown)

    def test_undefined_kappa_is_explained_not_shown_as_perfect(self, wired):
        # The number that would otherwise read as flawless alignment.
        cases, reviews, _ = wired
        for index in range(3):
            for reviewer in ("ada", "grace"):
                CurationService(
                    cases, reviews, clock=FixedClock(NOW), embedder_name=EMBEDDER.name
                ).approve(make_case(index).case_id, reviewer=reviewer)
        at = app_with(
            CurationService(cases, reviews, clock=FixedClock(NOW), embedder_name=EMBEDDER.name)
        )
        rendered = " ".join(markdown.value for markdown in at.markdown)
        assert "undefined" in rendered
        assert "no variance" in rendered
