"""Structured JSON/JSONL log files."""

import json

from evalmine.adapters.base import SourceRecord
from evalmine.adapters.jsonl import JsonlSource
from evalmine.core.validation import Rejected

RECORD = {
    "occurred_at": "2026-07-01T12:00:00Z",
    "feature": "support_chat",
    "model": "qwen3.5:9b",
    "provider": "ollama",
    "user_prompt": "How do I reset my password?",
    "response_text": "Open Settings.",
}


def write_jsonl(path, *records):
    path.write_text("\n".join(json.dumps(record) for record in records) + "\n")
    return path


class TestReading:
    def test_each_line_becomes_a_record(self, tmp_path):
        path = write_jsonl(tmp_path / "logs.jsonl", RECORD, RECORD | {"feature": "billing"})
        items = list(JsonlSource(path, synthetic=True).read())
        assert [type(item) for item in items] == [SourceRecord, SourceRecord]
        assert items[1].raw["feature"] == "billing"

    def test_source_reference_names_the_file_and_line(self, tmp_path):
        path = write_jsonl(tmp_path / "logs.jsonl", RECORD, RECORD)
        items = list(JsonlSource(path, synthetic=True).read())
        assert items[0].source == f"jsonl:{path}#1"
        assert items[1].source == f"jsonl:{path}#2"

    def test_blank_lines_are_skipped_silently(self, tmp_path):
        path = tmp_path / "logs.jsonl"
        path.write_text(json.dumps(RECORD) + "\n\n   \n" + json.dumps(RECORD) + "\n")
        assert len(list(JsonlSource(path, synthetic=True).read())) == 2

    def test_the_source_declares_whether_its_traffic_is_synthetic(self, tmp_path):
        path = write_jsonl(tmp_path / "logs.jsonl", RECORD)
        assert JsonlSource(path, synthetic=True).synthetic is True
        assert JsonlSource(path, synthetic=False).synthetic is False

    def test_a_whole_json_array_file_is_also_accepted(self, tmp_path):
        # Plenty of exporters write one JSON array rather than one object per
        # line, and requiring a conversion step before ingest is friction that
        # buys nothing.
        path = tmp_path / "logs.json"
        path.write_text(json.dumps([RECORD, RECORD]))
        assert len(list(JsonlSource(path, synthetic=True).read())) == 2


class TestMalformedInput:
    def test_a_bad_line_is_reported_and_the_rest_still_read(self, tmp_path):
        # One corrupt line must not take down a nightly ingest of half a million.
        path = tmp_path / "logs.jsonl"
        path.write_text(json.dumps(RECORD) + "\n{not json\n" + json.dumps(RECORD) + "\n")
        items = list(JsonlSource(path, synthetic=True).read())
        assert [type(item) for item in items] == [SourceRecord, Rejected, SourceRecord]
        assert items[1].source == f"jsonl:{path}#2"

    def test_a_non_object_line_is_rejected(self, tmp_path):
        path = tmp_path / "logs.jsonl"
        path.write_text('["a list is not a log record"]\n')
        items = list(JsonlSource(path, synthetic=True).read())
        assert isinstance(items[0], Rejected)

    def test_rejection_does_not_echo_the_line(self, tmp_path):
        path = tmp_path / "logs.jsonl"
        path.write_text('{"user_prompt": "my card is 4111111111111111"\n')
        items = list(JsonlSource(path, synthetic=True).read())
        assert isinstance(items[0], Rejected)
        assert "4111" not in repr(items[0])

    def test_a_missing_file_is_reported_not_raised(self, tmp_path):
        items = list(JsonlSource(tmp_path / "absent.jsonl", synthetic=True).read())
        assert len(items) == 1 and isinstance(items[0], Rejected)


class TestFieldMapping:
    def test_foreign_field_names_are_mapped_to_canonical_ones(self, tmp_path):
        # This is what "normalize across all LLM call sites" means in practice:
        # no two teams name these fields the same way.
        path = write_jsonl(
            tmp_path / "logs.jsonl",
            {
                "ts": "2026-07-01T12:00:00Z",
                "app": "support_chat",
                "llm": {"name": "qwen3.5:9b", "vendor": "ollama"},
                "input": "How do I reset my password?",
                "output": "Open Settings.",
                "usage": {"in": 41, "out": 17},
            },
        )
        source = JsonlSource(
            path,
            synthetic=True,
            field_map={
                "occurred_at": "ts",
                "feature": "app",
                "model": "llm.name",
                "provider": "llm.vendor",
                "user_prompt": "input",
                "response_text": "output",
                "prompt_tokens": "usage.in",
                "completion_tokens": "usage.out",
            },
        )
        raw = list(source.read())[0].raw
        assert raw["model"] == "qwen3.5:9b"
        assert raw["prompt_tokens"] == 41

    def test_a_missing_mapped_path_is_simply_absent(self, tmp_path):
        # Absent is validation's problem to report, with the field named. The
        # adapter's job stops at reading.
        path = write_jsonl(tmp_path / "logs.jsonl", {"ts": "2026-07-01T12:00:00Z"})
        source = JsonlSource(path, synthetic=True, field_map={"model": "llm.name"})
        assert "model" not in list(source.read())[0].raw
