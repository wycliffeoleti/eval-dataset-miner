"""Structured JSON logs: one object per line, or one array per file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Mapping

from evalmine.adapters.base import ReadResult, SourceRecord, apply_field_map
from evalmine.core.validation import Rejected


class JsonlSource:
    def __init__(
        self,
        path: str | Path,
        *,
        synthetic: bool,
        field_map: Mapping[str, str] | None = None,
    ) -> None:
        self._path = Path(path)
        self._synthetic = synthetic
        self._field_map = field_map

    @property
    def synthetic(self) -> bool:
        return self._synthetic

    def read(self) -> Iterator[ReadResult]:
        try:
            text = self._path.read_text(encoding="utf-8")
        except OSError as error:
            yield Rejected(
                reason=f"cannot read source file: {error.strerror or error}",
                source=f"jsonl:{self._path}",
            )
            return

        stripped = text.lstrip()
        if stripped.startswith("["):
            yield from self._read_array(stripped)
        else:
            yield from self._read_lines(text)

    def _read_array(self, text: str) -> Iterator[ReadResult]:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as error:
            yield Rejected(reason=f"invalid JSON: {error.msg}", source=f"jsonl:{self._path}")
            return
        for index, entry in enumerate(payload, start=1):
            yield self._to_result(entry, index)

    def _read_lines(self, text: str) -> Iterator[ReadResult]:
        for index, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as error:
                # The reason names the failure, never the line: rejections land
                # in reports and dashboards, and echoing the line would put
                # unredacted prompt text into both.
                yield Rejected(
                    reason=f"invalid JSON: {error.msg}",
                    source=f"jsonl:{self._path}#{index}",
                )
                continue
            yield self._to_result(entry, index)

    def _to_result(self, entry: Any, index: int) -> ReadResult:
        source = f"jsonl:{self._path}#{index}"
        if not isinstance(entry, Mapping):
            return Rejected(
                reason=f"expected a JSON object, got {type(entry).__name__}", source=source
            )
        return SourceRecord(raw=apply_field_map(entry, self._field_map), source=source)
