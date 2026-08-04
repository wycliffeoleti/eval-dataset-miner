"""The seam between "how a response is scored" and everything downstream.

A judge never raises. A model that returns prose instead of JSON, times out, or
is not running is an ordinary event in a batch of several hundred, and one of
them must not take down a run that has already paid for the rest. Failures are
returned as :class:`JudgeFailure` and counted, exactly as Phase 1 treats a
corrupt log line.

`prompt_version` is part of every verdict because the prompt *is* the
instrument. Change the wording and the scores move; without the version recorded,
a corpus scored under two prompts is indistinguishable from one scored
consistently, and no comparison across runs is trustworthy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from evalmine.classify.models import QualityVerdict
from evalmine.core.models import InteractionLog


@dataclass(frozen=True, slots=True)
class JudgeFailure:
    """Why one interaction could not be scored.

    Carries the log id and a reason, never the model's raw output: failures are
    printed in reports, and a model echoing the prompt back would put interaction
    text into a channel that never went through redaction review.
    """

    log_id: str
    reason: str


@runtime_checkable
class Judge(Protocol):
    @property
    def judge_id(self) -> str:
        """Identifies the judging model and its configuration."""
        ...

    @property
    def prompt_version(self) -> str:
        ...

    def assess(self, log: InteractionLog) -> QualityVerdict | JudgeFailure:
        ...


def cache_key(log_id: str, judge_id: str, prompt_version: str) -> str:
    """Identity of a judgement.

    All three parts matter: the same interaction scored by a different model, or
    the same model under a different prompt, is a different judgement and must
    not be served from cache.
    """
    return f"{log_id}|{judge_id}|{prompt_version}"
