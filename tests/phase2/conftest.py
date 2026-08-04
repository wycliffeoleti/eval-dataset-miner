"""Shared fixtures for Phase 2.

Ollama-backed tests are skipped unless the service answers, mirroring how the
PostgreSQL half of the store contract is skipped without a DSN. The default run
needs no services at all.
"""

from datetime import datetime, timedelta, timezone

import pytest

from evalmine.core.models import (
    CallStatus,
    FeedbackSignal,
    InteractionLog,
    RedactionReport,
    TokenUsage,
)
from evalmine.ollama import OllamaClient

UTC = timezone.utc
CLEAN = RedactionReport(policy_id="default/1")
BASE = datetime(2026, 7, 1, tzinfo=UTC)


def pytest_configure(config):  # pragma: no cover - pytest hook
    config.addinivalue_line("markers", "ollama: needs a reachable Ollama service")


@pytest.fixture(scope="session")
def ollama() -> OllamaClient:
    client = OllamaClient(timeout=300.0)
    if not client.available():
        pytest.skip("no Ollama service on 127.0.0.1:11434")
    return client


def make_log(index: int = 0, **overrides) -> InteractionLog:
    """A stored-shaped log. Redacted, so it is one the repository would accept."""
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


@pytest.fixture
def log_factory():
    return make_log
