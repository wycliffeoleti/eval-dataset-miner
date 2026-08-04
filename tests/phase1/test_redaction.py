"""PII redaction, applied before anything reaches storage."""

from datetime import datetime, timezone

import pytest

from evalmine.core.models import CallStatus, InteractionLog, TokenUsage
from evalmine.redaction.detector import RegexDetector, Span
from evalmine.redaction.engine import PLACEHOLDER_PATTERN, Redactor
from evalmine.redaction.rules import (
    DEFAULT_POLICY,
    RedactionPolicy,
    Rule,
    load_policy,
    luhn_ok,
)

UTC = timezone.utc


@pytest.fixture
def redactor() -> Redactor:
    return Redactor(DEFAULT_POLICY)


def make_log(**overrides) -> InteractionLog:
    fields = dict(
        log_id="a" * 64,
        occurred_at=datetime(2026, 7, 1, 12, 0, tzinfo=UTC),
        feature="support_chat",
        model="qwen3.5:9b",
        provider="ollama",
        user_prompt="Contact me at alice@example.com",
        response_text="I have noted alice@example.com.",
        status=CallStatus.OK,
        latency_ms=812,
        tokens=TokenUsage(prompt=41, completion=17),
        synthetic=True,
    )
    fields.update(overrides)
    return InteractionLog(**fields)


class TestLuhn:
    @pytest.mark.parametrize("number", ["4111111111111111", "5500005555555559", "79927398713"])
    def test_valid_numbers_pass(self, number):
        assert luhn_ok(number) is True

    @pytest.mark.parametrize("number", ["4111111111111112", "1234567890123456", ""])
    def test_invalid_numbers_fail(self, number):
        assert luhn_ok(number) is False


class TestDefaultRules:
    @pytest.mark.parametrize(
        "rule,text",
        [
            ("email", "write to alice.smith+tag@example.co.uk please"),
            ("email", "alice@example.com"),
            ("phone", "call +49 151 2345 6789 tomorrow"),
            ("ipv4", "the host was 192.168.10.14 at the time"),
            ("ipv6", "bound to 2001:0db8:85a3:0000:0000:8a2e:0370:7334 here"),
            ("credit_card", "card 4111 1111 1111 1111 declined"),
            ("iban", "send to DE89370400440532013000 today"),
            ("us_ssn", "ssn 123-45-6789 on file"),
            ("jwt", "token eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.dBjftJeZ4CVPmB92K27uhbUJU1p1r"),
            ("aws_access_key", "key AKIAIOSFODNN7EXAMPLE used"),
            ("api_key", "OPENAI_API_KEY=sk-abcd1234efgh5678ijkl for the run"),
            ("bearer_token", "Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345"),
        ],
    )
    def test_each_rule_fires_on_its_own_kind(self, redactor, rule, text):
        redacted, hits = redactor.redact_text(text)
        assert hits.get(rule, 0) == 1, f"{rule} did not fire on {text!r} -> {hits}"
        assert f"[REDACTED:{rule}]" in redacted

    @pytest.mark.parametrize(
        "text",
        [
            "the meeting is at 12:30:45 sharp",  # not an IPv6 address
            "order 1234567890123456 shipped",  # 16 digits, fails Luhn
            "version 1.2.3.4rc1 released",  # not an IPv4 address
            "we shipped 42 units",
        ],
    )
    def test_ordinary_text_is_left_alone(self, redactor, text):
        redacted, hits = redactor.redact_text(text)
        assert redacted == text
        assert hits == {}

    def test_a_luhn_valid_card_is_caught_but_an_order_number_is_not(self, redactor):
        text = "card 4111111111111111 for order 1234567890123456"
        redacted, hits = redactor.redact_text(text)
        assert hits == {"credit_card": 1}
        assert "1234567890123456" in redacted


class TestEngineBehaviour:
    def test_counts_every_occurrence(self, redactor):
        redacted, hits = redactor.redact_text("a@x.com and b@y.com and c@z.com")
        assert hits == {"email": 3}
        assert redacted == "[REDACTED:email] and [REDACTED:email] and [REDACTED:email]"

    def test_clean_text_is_returned_unchanged(self, redactor):
        assert redactor.redact_text("nothing to see") == ("nothing to see", {})

    def test_redaction_is_idempotent(self, redactor):
        once, first_hits = redactor.redact_text("mail alice@example.com now")
        twice, second_hits = redactor.redact_text(once)
        assert twice == once, "a second pass must not rewrite its own placeholders"
        assert second_hits == {}
        assert first_hits == {"email": 1}

    def test_existing_placeholders_are_protected_regions(self, redactor):
        # Whatever a rule thinks it sees inside "[REDACTED:...]", it must not
        # touch it. This is what makes idempotence structural rather than a
        # property that happens to hold for today's rule set.
        text = "see [REDACTED:email] and also real@example.com"
        redacted, hits = redactor.redact_text(text)
        assert redacted == "see [REDACTED:email] and also [REDACTED:email]"
        assert hits == {"email": 1}

    def test_overlapping_matches_resolve_to_the_longer_span(self, redactor):
        # An email is a substring of many longer secrets. Taking the longest
        # match means the wider secret is removed rather than half of it.
        policy = RedactionPolicy(
            policy_id="test/1",
            rules=(
                Rule(name="short", pattern=r"bcd"),
                Rule(name="long", pattern=r"abcde"),
            ),
        )
        redacted, hits = Redactor(policy).redact_text("xxabcdexx")
        assert redacted == "xx[REDACTED:long]xx"
        assert hits == {"long": 1}

    def test_equal_length_overlap_resolves_by_policy_order(self):
        policy = RedactionPolicy(
            policy_id="test/1",
            rules=(Rule(name="first", pattern=r"ab"), Rule(name="second", pattern=r"ab")),
        )
        redacted, _ = Redactor(policy).redact_text("ab")
        assert redacted == "[REDACTED:first]"

    def test_disabled_rules_do_not_fire(self):
        policy = RedactionPolicy(
            policy_id="test/1",
            rules=(Rule(name="email", pattern=r"\S+@\S+", enabled=False),),
        )
        assert Redactor(policy).redact_text("a@b.com") == ("a@b.com", {})

    def test_placeholder_pattern_matches_what_the_engine_writes(self, redactor):
        redacted, _ = redactor.redact_text("a@b.com")
        assert PLACEHOLDER_PATTERN.fullmatch(redacted)


class TestRedactLog:
    def test_all_three_text_fields_are_redacted(self, redactor):
        log = make_log(
            system_prompt="Known customer: bob@example.com",
            user_prompt="I am alice@example.com",
            response_text="Hello alice@example.com",
        )
        clean = redactor.redact_log(log)
        assert "@example.com" not in clean.user_prompt
        assert "@example.com" not in clean.response_text
        # RAG system prompts routinely embed retrieved customer records, so the
        # system prompt is a real leak channel, not app-authored boilerplate.
        assert "@example.com" not in clean.system_prompt

    def test_report_records_field_rule_and_count(self, redactor):
        clean = redactor.redact_log(make_log())
        assert clean.redaction is not None
        assert clean.redaction.policy_id == DEFAULT_POLICY.policy_id
        recorded = {(hit.field, hit.rule): hit.count for hit in clean.redaction.hits}
        assert recorded == {("user_prompt", "email"): 1, ("response_text", "email"): 1}

    def test_a_clean_log_still_gets_a_report(self, redactor):
        # "Redacted, found nothing" must be distinguishable from "never
        # redacted", or an unprocessed record looks identical to a clean one and
        # the store's refusal to hold unredacted text means nothing.
        clean = redactor.redact_log(make_log(user_prompt="hello", response_text="hi"))
        assert clean.redaction is not None
        assert clean.redaction.total_hits == 0

    def test_log_id_survives_redaction(self, redactor):
        log = make_log()
        assert redactor.redact_log(log).log_id == log.log_id

    def test_two_prompts_differing_only_in_pii_stay_distinct(self, redactor):
        # They redact to identical text. If identity were derived after
        # redaction they would collide and one would be silently dropped, so the
        # fingerprint is taken from the record as it arrived.
        from evalmine.core.validation import Accepted, normalize

        def ingest(email: str):
            result = normalize(
                {
                    "occurred_at": "2026-07-01T12:00:00Z",
                    "feature": "support_chat",
                    "model": "qwen3.5:9b",
                    "provider": "ollama",
                    "user_prompt": f"my address is {email}",
                    "response_text": "noted",
                },
                source="s",
                synthetic=True,
            )
            assert isinstance(result, Accepted)
            return redactor.redact_log(result.log)

        alice, bob = ingest("alice@example.com"), ingest("bob@example.com")
        assert alice.user_prompt == bob.user_prompt
        assert alice.log_id != bob.log_id

    def test_original_log_is_not_mutated(self, redactor):
        log = make_log()
        redactor.redact_log(log)
        assert log.user_prompt == "Contact me at alice@example.com"
        assert log.redaction is None


class TestPolicyLoading:
    def test_default_policy_has_a_stable_identifier(self):
        assert DEFAULT_POLICY.policy_id.startswith("default/")

    def test_policy_loads_from_toml(self, tmp_path):
        path = tmp_path / "policy.toml"
        path.write_text(
            """
policy_id = "custom/1"

[[rule]]
name = "employee_id"
pattern = "EMP-[0-9]{6}"

[[rule]]
name = "email"
pattern = "\\\\S+@\\\\S+"
enabled = false
"""
        )
        policy = load_policy(path)
        assert policy.policy_id == "custom/1"
        redacted, hits = Redactor(policy).redact_text("EMP-004217 wrote to a@b.com")
        assert hits == {"employee_id": 1}
        assert "a@b.com" in redacted

    def test_invalid_regex_is_rejected_at_load_time(self, tmp_path):
        # A broken pattern must fail when the policy is loaded, not silently
        # skip records halfway through a nightly run.
        path = tmp_path / "policy.toml"
        path.write_text('policy_id = "bad/1"\n[[rule]]\nname = "x"\npattern = "([a-z"\n')
        with pytest.raises(ValueError, match="x"):
            load_policy(path)

    def test_duplicate_rule_names_are_rejected(self, tmp_path):
        path = tmp_path / "policy.toml"
        path.write_text(
            'policy_id = "dup/1"\n'
            '[[rule]]\nname = "x"\npattern = "a"\n'
            '[[rule]]\nname = "x"\npattern = "b"\n'
        )
        with pytest.raises(ValueError, match="x"):
            load_policy(path)


class TestDetectorProtocol:
    def test_a_custom_detector_participates_in_redaction(self):
        # The seam that lets a spaCy or Presidio NER detector drop in later
        # without the engine changing.
        class NamesDetector:
            def detect(self, text: str):
                start = text.find("Wycliffe")
                if start >= 0:
                    yield Span(start=start, end=start + len("Wycliffe"), rule="person")

        redactor = Redactor(DEFAULT_POLICY, detectors=(NamesDetector(),))
        redacted, hits = redactor.redact_text("Wycliffe wrote to a@b.com")
        assert redacted == "[REDACTED:person] wrote to [REDACTED:email]"
        assert hits == {"person": 1, "email": 1}

    def test_regex_detector_yields_spans(self):
        spans = list(RegexDetector(DEFAULT_POLICY).detect("a@b.com"))
        assert spans == [Span(start=0, end=7, rule="email")]
