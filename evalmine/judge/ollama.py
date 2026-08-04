"""LLM-as-judge against a local Ollama model.

Model choice was made by measurement rather than by size. `nemotron-3-nano:4b`
answers in ~5s with clean unwrapped JSON; `gemma4:e4b` takes ~12s and fences its
JSON in a markdown block; `qwen3.5:9b` is a reasoning model that spent 700 tokens
thinking and returned an empty response. At several hundred records per run, and
with Phase 3 planning to judge each record more than once for confidence, the
difference decides whether the pipeline is usable.

Parsing is deliberately forgiving. Small models wrap JSON in code fences, prefix
it with "Here is my assessment:", and occasionally emit a float where an integer
was asked for. Every one of those is a well-formed judgement wearing the wrong
clothes, and rejecting them would throw away work already paid for. What is *not*
forgiven is a missing or out-of-range score: inventing a value there would put
fabricated data into the eval set.
"""

from __future__ import annotations

import json
import re
from typing import Any

from evalmine.classify.models import QualityVerdict
from evalmine.core.models import InteractionLog
from evalmine.judge.base import JudgeFailure
from evalmine.ollama import OllamaClient, OllamaError

DEFAULT_MODEL = "nemotron-3-nano:4b"

#: Bump on any wording change. Scores move when the prompt moves, and a corpus
#: scored under two prompts must be distinguishable from a consistent one.
PROMPT_VERSION = "quality/1"

PROMPT_TEMPLATE = """You are grading the quality of an AI assistant's response.

Grade three dimensions from 1 to 5, where 1 is very poor and 5 is excellent:
- helpful: does it address what the user actually asked?
- accurate: is it correct and free of invented detail?
- complete: does it cover the question, or does it stop short?

Then give an overall score from 1 to 5.

Reply with ONLY a JSON object, no other text:
{{"helpful": N, "accurate": N, "complete": N, "score": N, "reason": "one sentence"}}

--- SYSTEM PROMPT ---
{system_prompt}

--- USER PROMPT ---
{user_prompt}

--- ASSISTANT RESPONSE ---
{response_text}
"""

#: Long inputs are truncated: a runaway prompt would otherwise blow the context
#: window and turn one bad record into a failed batch.
MAX_FIELD_CHARS = 4000

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


class OllamaJudge:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        client: OllamaClient | None = None,
        max_tokens: int = 300,
    ) -> None:
        self._model = model
        self._client = client or OllamaClient(timeout=300.0)
        self._max_tokens = max_tokens

    @property
    def judge_id(self) -> str:
        return f"ollama/{self._model}"

    @property
    def prompt_version(self) -> str:
        return PROMPT_VERSION

    def assess(self, log: InteractionLog) -> QualityVerdict | JudgeFailure:
        # A call that produced no response has nothing to grade, and asking a
        # model to score an empty string wastes five seconds to be told so.
        if not log.response_text.strip():
            return QualityVerdict(
                score=1, helpful=1, accurate=1, complete=1,
                rationale=f"no response to grade; the call ended as {log.status.value}",
                judge_id=self.judge_id, prompt_version=self.prompt_version,
            )

        prompt = PROMPT_TEMPLATE.format(
            system_prompt=_clip(log.system_prompt) or "(none)",
            user_prompt=_clip(log.user_prompt),
            response_text=_clip(log.response_text),
        )
        try:
            raw = self._client.generate(
                self._model, prompt, options={"num_predict": self._max_tokens}
            )
        except OllamaError as error:
            return JudgeFailure(log_id=log.log_id, reason=f"judge unreachable: {error}")

        parsed = parse_verdict(raw)
        if parsed is None:
            # The reason names the failure mode, never the model's output: this
            # text is printed in reports, and a model that echoed the prompt back
            # would leak interaction text into a channel nobody reviewed.
            return JudgeFailure(
                log_id=log.log_id, reason="model did not return a usable JSON verdict"
            )
        return QualityVerdict(
            **parsed, judge_id=self.judge_id, prompt_version=self.prompt_version
        )


def parse_verdict(raw: str) -> dict[str, Any] | None:
    """Pull a verdict out of whatever the model actually said.

    Returns ``None`` when no usable scores are present. Missing sub-dimensions
    fall back to the overall score, which is a reading of what the model meant
    rather than an invention; a missing *overall* score is not recoverable.
    """
    match = _JSON_OBJECT.search(raw.strip())
    if not match:
        return None
    try:
        payload = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None

    score = _score(payload.get("score"))
    if score is None:
        return None
    return {
        "score": score,
        "helpful": _score(payload.get("helpful")) or score,
        "accurate": _score(payload.get("accurate")) or score,
        "complete": _score(payload.get("complete")) or score,
        "rationale": str(payload.get("reason") or payload.get("rationale") or "").strip()
        or "no reason given",
    }


def _score(value: Any) -> int | None:
    """Coerce a model's idea of a score into 1–5, or give up.

    Floats and numeric strings are accepted — they are the right answer in the
    wrong type. Out-of-range values are *not* clamped: a model answering 8 has
    misunderstood the scale, and silently folding that to 5 would record a
    confident judgement the model never made.
    """
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = round(float(value))
    except (TypeError, ValueError):
        return None
    return number if 1 <= number <= 5 else None


def _clip(text: str) -> str:
    return text if len(text) <= MAX_FIELD_CHARS else text[:MAX_FIELD_CHARS] + " […truncated]"
