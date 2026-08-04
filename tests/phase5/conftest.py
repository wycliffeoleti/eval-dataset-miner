"""Shared fixtures for Phase 5."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from evalmine.classify.models import Difficulty
from evalmine.clock import FixedClock
from evalmine.curation.service import CurationService
from evalmine.embedding.fixture import HashingEmbedder
from evalmine.labeling.models import (
    Assertion,
    AssertionKind,
    CaseStatus,
    Confidence,
    EvalCase,
    ExpectedBehaviour,
    Golden,
    LabelSet,
    Provenance,
    ReviewItem,
)
from evalmine.store.evalcases_memory import MemoryEvalCaseRepository
from evalmine.store.reviews_memory import MemoryReviewRepository

UTC = timezone.utc
NOW = datetime(2026, 8, 4, 9, 0, tzinfo=UTC)
EMBEDDER = HashingEmbedder(dimensions=256)

PROMPTS = (
    "How do I reset my password in the security settings?",
    "Why was my invoice charged twice this month?",
    "My python loop skips the last element, what is wrong?",
    "How do I reset the password on my account settings page?",
    "Where can I see my invoice and billing history?",
)


def make_case(index: int = 0, **overrides) -> EvalCase:
    prompt = overrides.pop("prompt", PROMPTS[index % len(PROMPTS)])
    labels = overrides.pop(
        "labels",
        LabelSet(
            expected_quality=4,
            expected_behaviour=ExpectedBehaviour.ANSWER,
            behaviour_provenance=Provenance.MODEL,
            confidence=Confidence(score_agreement=0.67, behaviour_agreement=1.0, runs=3),
            must_contain=(Assertion(text="settings", kind=AssertionKind.MUST_CONTAIN),),
        ),
    )
    fields = dict(
        case_id=f"{index:064d}",
        log_id=f"{index:064d}",
        source_run_id="run-phase2",
        created_at=NOW - timedelta(hours=2),
        prompt=prompt,
        labels=labels,
        golden=Golden(reference="Open Settings, then Security.", model="fixture"),
        difficulty=Difficulty.SIMPLE,
        status=CaseStatus.REVIEW,
        cluster_id=index % 2,
    )
    fields.update(overrides)
    return EvalCase(**fields)


def a_queue_item(index: int = 0) -> ReviewItem:
    return ReviewItem(
        case_id=f"{index:064d}",
        log_id=f"{index:064d}",
        reason="labelling runs disagreed (confidence 0.67)",
        confidence=Confidence(score_agreement=0.67, behaviour_agreement=1.0, runs=3),
        run_scores=(5, 4, 2),
    )


def populated(count: int = 5, *, queue_all: bool = True):
    """A case store with `count` queued cases and their embeddings."""
    cases = MemoryEvalCaseRepository()
    for index in range(count):
        case = make_case(index)
        cases.add(
            case,
            embedding=EMBEDDER.embed([case.prompt])[0],
            embedder=EMBEDDER.name,
        )
        if queue_all:
            cases.enqueue_review(a_queue_item(index), at=NOW - timedelta(hours=1))
    return cases


@pytest.fixture
def cases():
    return populated()


@pytest.fixture
def reviews():
    return MemoryReviewRepository()


@pytest.fixture
def service(cases, reviews):
    return CurationService(
        cases, reviews, clock=FixedClock(NOW), embedder_name=EMBEDDER.name
    )
