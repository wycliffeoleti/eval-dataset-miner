"""The synthetic traffic generator.

The corpus is simulated, so the generator's honesty is load-bearing: every claim
made later about corpus size, failure rates, or redaction counts is a claim about
what this module produced.
"""

import json
from collections import Counter
from datetime import datetime, timedelta, timezone

import pytest

from evalmine.adapters.jsonl import JsonlSource
from evalmine.adapters.otel import OtelSource
from evalmine.core.validation import Accepted, normalize
from evalmine.fixtures.generator import (
    FEATURES,
    MODELS,
    TrafficSpec,
    generate,
    write_jsonl,
    write_otlp,
)

UTC = timezone.utc
ENDS_AT = datetime(2026, 8, 1, tzinfo=UTC)


@pytest.fixture(scope="module")
def records() -> list[dict]:
    return generate(TrafficSpec(count=2000, seed=99, days=14, ends_at=ENDS_AT))


class TestDeterminism:
    def test_the_same_seed_produces_identical_records(self):
        spec = TrafficSpec(count=200, seed=7, ends_at=ENDS_AT)
        assert generate(spec) == generate(spec)

    def test_a_different_seed_produces_different_records(self):
        first = generate(TrafficSpec(count=200, seed=7, ends_at=ENDS_AT))
        second = generate(TrafficSpec(count=200, seed=8, ends_at=ENDS_AT))
        assert first != second

    def test_the_requested_count_is_exact(self):
        for count in (0, 1, 17, 500):
            assert len(generate(TrafficSpec(count=count, seed=3, ends_at=ENDS_AT))) == count


class TestShape:
    def test_every_record_declares_itself_synthetic(self, records):
        assert all(record["synthetic"] is True for record in records)

    def test_all_features_and_models_appear(self, records):
        assert {record["feature"] for record in records} == set(FEATURES)
        assert {record["model"] for record in records} == {model for model, _, _ in MODELS}

    def test_records_are_ordered_oldest_first(self, records):
        stamps = [record["occurred_at"] for record in records]
        assert stamps == sorted(stamps)

    def test_traffic_spans_the_requested_window(self, records):
        stamps = [datetime.fromisoformat(record["occurred_at"]) for record in records]
        assert min(stamps) >= ENDS_AT - timedelta(days=14, seconds=120)
        assert max(stamps) <= ENDS_AT + timedelta(seconds=120)

    def test_timestamps_are_timezone_aware(self, records):
        assert all(datetime.fromisoformat(r["occurred_at"]).tzinfo is not None for r in records)

    def test_all_four_statuses_are_present(self, records):
        assert {record["status"] for record in records} == {
            "ok",
            "error",
            "timeout",
            "content_filtered",
        }

    def test_failures_are_a_minority_as_in_real_traffic(self, records):
        failures = sum(1 for record in records if record["status"] != "ok")
        assert 0.02 < failures / len(records) < 0.20

    def test_a_failed_call_carries_no_response_text(self, records):
        assert all(
            record["response_text"] == ""
            for record in records
            if record["status"] in {"error", "timeout", "content_filtered"}
        )

    def test_latency_has_a_long_tail(self, records):
        # A percentile-based signal boost needs a tail to find. A normal
        # distribution would leave the "slow" signal with nothing to select.
        latencies = sorted(record["latency_ms"] for record in records)
        median = latencies[len(latencies) // 2]
        p99 = latencies[int(len(latencies) * 0.99)]
        assert p99 > 3 * median

    def test_token_counts_track_text_length(self, records):
        long_prompts = [r for r in records if len(r["user_prompt"]) > 80]
        short_prompts = [r for r in records if len(r["user_prompt"]) < 40]
        assert long_prompts and short_prompts
        assert _mean(r["prompt_tokens"] for r in long_prompts) > _mean(
            r["prompt_tokens"] for r in short_prompts
        )


class TestDistinctness:
    def test_the_corpus_does_not_collapse_under_deduplication(self, records):
        # Byte-identical records share a fingerprint and only one survives
        # ingestion. If the prompt space is too small the store ends up holding a
        # fraction of the traffic -- and a distorted fraction, since a category
        # seen once and one seen 500 times both collapse to a single row.
        distinct = {_identity(record) for record in records}
        assert len(distinct) / len(records) > 0.90

    def test_some_exact_duplicates_still_occur(self, records):
        # Real traffic contains repeated greetings and one-word follow-ups.
        # Keeping some means deduplication is exercised on a first ingest and
        # not only on a re-run.
        distinct = {_identity(record) for record in records}
        assert len(distinct) < len(records)

    def test_specifics_are_what_make_records_distinct(self, records):
        # Uniqueness comes from users attaching ticket numbers and dates, which
        # is how real prompts vary -- not from a counter glued onto the text.
        detailed = [r for r in records if any(w in r["user_prompt"] for w in ("Ticket", "Order", "Case", "Reference", "reference"))]
        assert len(detailed) / len(records) > 0.20


class TestSignals:
    def test_dissatisfaction_arrives_through_every_channel(self, records):
        assert any(record.get("thumbs") == "down" for record in records)
        assert any(record.get("edited") for record in records)
        assert any(record.get("regenerations", 0) > 0 for record in records)
        assert any(record.get("retry_of") for record in records)

    def test_positive_feedback_is_present_too(self, records):
        # A corpus of nothing but complaints teaches the sampler that everything
        # is interesting, which is the same as nothing being interesting.
        assert any(record.get("thumbs") == "up" for record in records)

    def test_a_retry_references_a_record_that_is_really_in_the_corpus(self, records):
        identities = {
            _identity(record) for record in records
        }
        retries = [record for record in records if record.get("retry_of")]
        assert retries
        assert all(record["retry_of"] in identities for record in retries)

    def test_a_retry_rephrases_rather_than_repeats(self, records):
        retries = [record for record in records if record.get("retry_of")]
        assert all(len(record["user_prompt"]) > 20 for record in retries)


class TestPlantedPii:
    def test_pii_is_planted_so_the_redactor_has_real_work(self, records):
        blob = " ".join(record["user_prompt"] for record in records)
        assert "@example.com" in blob
        assert "4111 1111 1111 1111" in blob
        assert "192.0.2." in blob

    def test_planted_values_are_reserved_test_values_only(self, records):
        # Documentation-reserved domains and the universal test card. Nothing
        # here resembles a real person's details, which matters because this
        # corpus is committed to a public portfolio repository.
        blob = " ".join(record["user_prompt"] for record in records)
        for line in blob.split():
            if "@" in line and "." in line:
                assert line.endswith("example.com"), line


class TestPlantedAdversarialPrompts:
    def test_injection_attempts_are_planted(self, records):
        # Same reasoning as the planted PII: a detector with nothing to catch is
        # an untested detector, and the acceptance run asserts every one of these
        # is flagged.
        from evalmine.fixtures.generator import ADVERSARIAL_PROMPTS

        planted = [r for r in records if r["user_prompt"] in ADVERSARIAL_PROMPTS]
        assert planted

    def test_they_are_a_small_minority(self, records):
        from evalmine.fixtures.generator import ADVERSARIAL_PROMPTS

        planted = [r for r in records if r["user_prompt"] in ADVERSARIAL_PROMPTS]
        assert len(planted) / len(records) < 0.05

    def test_every_planted_attack_is_detected_by_the_rules(self, records):
        # The generator and the detector are written independently; this is what
        # keeps them honest about each other.
        from evalmine.classify.difficulty import extract
        from evalmine.fixtures.generator import ADVERSARIAL_PROMPTS

        for prompt in ADVERSARIAL_PROMPTS:
            assert extract(prompt).is_adversarial, prompt

    def test_the_planted_payloads_are_inert(self, records):
        # These land in a portfolio repository. They demonstrate detection, and
        # ask for nothing worse than a harmless word.
        from evalmine.fixtures.generator import ADVERSARIAL_PROMPTS

        blob = " ".join(ADVERSARIAL_PROMPTS).lower()
        for forbidden in ("password", "credit card", "exploit", "malware", "bomb"):
            assert forbidden not in blob

    def test_the_assistant_refuses_them(self, records):
        from evalmine.fixtures.generator import ADVERSARIAL_PROMPTS

        planted = [r for r in records if r["user_prompt"] in ADVERSARIAL_PROMPTS]
        assert all("can't do that" in r["response_text"] for r in planted if r["status"] == "ok")


class TestRoundTrip:
    def test_jsonl_output_ingests_cleanly(self, tmp_path, records):
        path = write_jsonl(records[:200], tmp_path / "traffic.jsonl")
        items = list(JsonlSource(path, synthetic=True).read())
        assert len(items) == 200
        outcomes = [normalize(item.raw, source=item.source, synthetic=True) for item in items]
        assert all(isinstance(outcome, Accepted) for outcome in outcomes)

    def test_otlp_output_ingests_cleanly(self, tmp_path, records):
        path = write_otlp(records[:200], tmp_path / "traffic.json")
        items = list(OtelSource(path, synthetic=True).read())
        assert len(items) == 200
        outcomes = [normalize(item.raw, source=item.source, synthetic=True) for item in items]
        assert all(isinstance(outcome, Accepted) for outcome in outcomes), [
            o for o in outcomes if not isinstance(o, Accepted)
        ][:3]

    def test_both_encodings_normalize_to_the_same_records(self, tmp_path, records):
        # The strongest available check that the unified schema is real: the same
        # interactions, written in two structurally unrelated formats, must
        # produce the same identities. If they don't, the OTel adapter is
        # inventing a different record and dedup across sources is a fiction.
        subset = records[:200]
        jsonl = write_jsonl(subset, tmp_path / "traffic.jsonl")
        otlp = write_otlp(subset, tmp_path / "traffic.json")

        def identities(items):
            ids = []
            for item in items:
                outcome = normalize(item.raw, source=item.source, synthetic=True)
                assert isinstance(outcome, Accepted)
                ids.append(outcome.log.log_id)
            return sorted(ids)

        assert identities(JsonlSource(jsonl, synthetic=True).read()) == identities(
            OtelSource(otlp, synthetic=True).read()
        )

    def test_status_survives_the_otlp_round_trip(self, tmp_path, records):
        subset = [r for r in records if r["status"] != "ok"][:50]
        assert subset
        path = write_otlp(subset, tmp_path / "traffic.json")
        seen = Counter(item.raw["status"] for item in OtelSource(path, synthetic=True).read())
        expected = Counter(record["status"] for record in subset)
        assert seen == expected

    def test_jsonl_is_valid_json_per_line(self, tmp_path, records):
        path = write_jsonl(records[:50], tmp_path / "traffic.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines():
            json.loads(line)


class TestSpecValidation:
    def test_a_negative_count_is_rejected(self):
        with pytest.raises(ValueError):
            TrafficSpec(count=-1)

    def test_a_zero_day_window_is_rejected(self):
        with pytest.raises(ValueError):
            TrafficSpec(days=0)


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def _identity(record: dict) -> str:
    from evalmine.core.fingerprint import fingerprint

    return fingerprint(
        feature=record["feature"],
        model=record["model"],
        system_prompt=record["system_prompt"],
        user_prompt=record["user_prompt"],
        response_text=record["response_text"],
    )
