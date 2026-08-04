"""Content fingerprinting -- the identity that makes re-ingestion idempotent."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from evalmine.core.fingerprint import (
    FINGERPRINT_VERSION,
    canonical_text,
    fingerprint,
    fingerprint_of,
)
from evalmine.core.models import CallStatus, InteractionLog, TokenUsage

UTC = timezone.utc
VECTORS = Path(__file__).parent / "vectors" / "fingerprints.json"


def make_log(**overrides) -> InteractionLog:
    fields = dict(
        log_id="placeholder",
        occurred_at=datetime(2026, 7, 1, 12, 0, tzinfo=UTC),
        feature="support_chat",
        model="qwen3.5:9b",
        provider="ollama",
        user_prompt="How do I reset my password?",
        response_text="Open Settings, then Security.",
        status=CallStatus.OK,
        latency_ms=812,
        tokens=TokenUsage(prompt=41, completion=17),
        synthetic=True,
    )
    fields.update(overrides)
    return InteractionLog(**fields)


class TestCanonicalText:
    def test_line_endings_are_normalised(self):
        assert canonical_text("a\r\nb") == canonical_text("a\nb")

    def test_surrounding_whitespace_is_stripped(self):
        assert canonical_text("  hello  ") == "hello"

    def test_internal_whitespace_runs_collapse(self):
        assert canonical_text("a \t\n b") == "a b"

    def test_unicode_is_normalised_to_nfc(self):
        # "é" as one codepoint and as "e" + combining acute are the same string
        # to a reader, so they must be the same log to the deduplicator.
        assert canonical_text("café") == canonical_text("café")

    def test_case_is_preserved(self):
        # Phase 1 dedups *identical* logs, not semantically similar ones. Case
        # folding here would silently merge two genuinely different prompts;
        # near-duplicate detection is Phase 3's job and uses embeddings.
        assert canonical_text("Reset") != canonical_text("reset")


class TestFingerprint:
    def test_is_a_sha256_hex_digest(self):
        digest = fingerprint_of(make_log())
        assert len(digest) == 64
        assert set(digest) <= set("0123456789abcdef")

    def test_identical_content_gives_an_identical_digest(self):
        assert fingerprint_of(make_log()) == fingerprint_of(make_log())

    @pytest.mark.parametrize(
        "overrides",
        [
            {"user_prompt": "How do I reset my PIN?"},
            {"system_prompt": "You are terse."},
            {"model": "gemma4:e4b"},
            {"feature": "billing_chat"},
            {"response_text": "Open Settings, then Privacy."},
        ],
    )
    def test_every_identifying_field_changes_the_digest(self, overrides):
        assert fingerprint_of(make_log()) != fingerprint_of(make_log(**overrides))

    @pytest.mark.parametrize(
        "overrides",
        [
            {"occurred_at": datetime(2019, 1, 1, tzinfo=UTC)},
            {"latency_ms": 5},
            {"tokens": TokenUsage(prompt=1, completion=1)},
            {"session_id": "s-999"},
            {"source": "jsonl:/somewhere/else.jsonl#7"},
            {"synthetic": False},
        ],
    )
    def test_incidental_fields_do_not_change_the_digest(self, overrides):
        # The same conversation re-exported with a new timestamp, from a new
        # file, after a latency measurement changed, is still the same log. If
        # any of these entered the hash, a nightly re-ingest would duplicate the
        # entire corpus every night.
        assert fingerprint_of(make_log()) == fingerprint_of(make_log(**overrides))

    def test_field_boundaries_cannot_be_forged(self):
        # Naive concatenation lets content shift across a field boundary and
        # collide. Length-prefixing each field is what prevents it.
        a = fingerprint(feature="ab", model="c", system_prompt="", user_prompt="p", response_text="r")
        b = fingerprint(feature="a", model="bc", system_prompt="", user_prompt="p", response_text="r")
        assert a != b

    def test_whitespace_reformatting_does_not_change_the_digest(self):
        assert fingerprint_of(make_log(user_prompt="How do I reset my password?")) == (
            fingerprint_of(make_log(user_prompt="  How  do I reset\nmy password?  "))
        )

    def test_version_is_part_of_the_hash_input(self):
        # Changing the algorithm must change every id rather than silently
        # producing new digests that collide with the old scheme's namespace.
        assert FINGERPRINT_VERSION
        direct = fingerprint(
            feature="support_chat",
            model="qwen3.5:9b",
            system_prompt="",
            user_prompt="How do I reset my password?",
            response_text="Open Settings, then Security.",
        )
        assert direct == fingerprint_of(make_log())


class TestFrozenVectors:
    """Digests are pinned to a file so a refactor cannot quietly re-key the store."""

    def test_digests_match_the_recorded_vectors(self):
        vectors = json.loads(VECTORS.read_text())
        assert vectors["version"] == FINGERPRINT_VERSION
        for case in vectors["cases"]:
            assert fingerprint(**case["input"]) == case["digest"], case["name"]
