"""A deterministic judge that needs no model.

The default everywhere except the real path. It scores from signals the corpus
already carries — the call failed, the user asked again, the response is empty —
which is not what a real judge does, but is enough to exercise every consumer of
a verdict: polarity, storage, caching, difficulty adjudication, reporting.

It is deliberately *not* a good judge. It cannot tell whether an answer is
correct, and pretending otherwise would make the fixture a rival implementation
rather than a stand-in. What it guarantees is determinism and a realistic spread
of scores, so tests that assert on distributions have something to assert on.
"""

from __future__ import annotations

import hashlib

from evalmine.classify.models import QualityVerdict
from evalmine.core.models import InteractionLog, Thumbs
from evalmine.judge.base import JudgeFailure

PROMPT_VERSION = "fixture/1"


class FixtureJudge:
    @property
    def judge_id(self) -> str:
        return "fixture"

    @property
    def prompt_version(self) -> str:
        return PROMPT_VERSION

    def assess(self, log: InteractionLog) -> QualityVerdict | JudgeFailure:
        score, reason = self._score(log)
        return QualityVerdict(
            score=score,
            # A failed call is unhelpful, inaccurate and incomplete alike; a
            # good one is graded slightly unevenly so tests can tell the
            # sub-dimensions apart from the overall score.
            helpful=score,
            accurate=max(1, min(5, score + self._jitter(log, "accurate"))),
            complete=max(1, min(5, score + self._jitter(log, "complete"))),
            rationale=reason,
            judge_id=self.judge_id,
            prompt_version=self.prompt_version,
        )

    def _score(self, log: InteractionLog) -> tuple[int, str]:
        if log.status.is_failure or not log.response_text:
            return 1, f"the call ended as {log.status.value} with no usable response"
        if log.feedback.thumbs is Thumbs.DOWN:
            return 2, "the user marked this response as unhelpful"
        if log.feedback.retry_of is not None:
            return 2, "the user rephrased and asked again"
        if log.feedback.thumbs is Thumbs.UP:
            return 5, "the user marked this response as helpful"
        # No explicit signal. Spread deterministically across 3-5 so a corpus of
        # unremarkable interactions still produces a distribution.
        return 3 + self._draw(log, "score") % 3, "no explicit feedback; scored on content only"

    def _jitter(self, log: InteractionLog, salt: str) -> int:
        return self._draw(log, salt) % 3 - 1

    @staticmethod
    def _draw(log: InteractionLog, salt: str) -> int:
        digest = hashlib.sha256(f"{salt}:{log.log_id}".encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big")
