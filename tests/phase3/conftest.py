"""Shared fixtures for Phase 3."""

from datetime import datetime, timedelta, timezone

import pytest

from evalmine.classify.models import (
    Annotation,
    Difficulty,
    DifficultySource,
    QualityVerdict,
)
from evalmine.core.models import (
    CallStatus,
    FeedbackSignal,
    InteractionLog,
    RedactionReport,
    TokenUsage,
)
from evalmine.ollama import OllamaClient

UTC = timezone.utc
BASE = datetime(2026, 8, 1, tzinfo=UTC)
CLEAN = RedactionReport(policy_id="default/1")
RUN_ID = "run-phase2"


@pytest.fixture(scope="session")
def ollama() -> OllamaClient:
    client = OllamaClient(timeout=600.0)
    if not client.available():
        pytest.skip("no Ollama service on 127.0.0.1:11434")
    return client


def make_log(index: int = 0, **overrides) -> InteractionLog:
    fields = dict(
        log_id=f"{index:064d}",
        occurred_at=BASE + timedelta(minutes=index),
        feature="support_chat",
        model="qwen3.5:9b",
        provider="ollama",
        user_prompt=f"How do I reset my password? Ticket {100000 + index}.",
        response_text="Open Settings, then Security, then Reset password.",
        status=CallStatus.OK,
        latency_ms=800,
        tokens=TokenUsage(prompt=20, completion=12),
        synthetic=True,
        feedback=FeedbackSignal(),
        redaction=CLEAN,
    )
    fields.update(overrides)
    return InteractionLog(**fields)


def make_annotation(index: int = 0, *, score: int | None = 4, **overrides) -> Annotation:
    fields = dict(
        log_id=f"{index:064d}",
        run_id=RUN_ID,
        cluster_id=1,
        cluster_probability=0.9,
        difficulty=Difficulty.SIMPLE,
        difficulty_source=DifficultySource.FEATURES,
        quality=(
            QualityVerdict(
                score=score, helpful=score, accurate=score, complete=score,
                rationale="because", judge_id="fixture", prompt_version="fixture/1",
            )
            if score is not None
            else None
        ),
    )
    fields.update(overrides)
    return Annotation(**fields)


@pytest.fixture
def log_factory():
    return make_log


@pytest.fixture
def annotation_factory():
    return make_annotation
