"""How hard a prompt is: simple, moderate, hard, or adversarial.

Difficulty labels exist to balance the eval dataset. A set made entirely of
simple questions proves a model can do the easy thing; one made entirely of hard
ones cannot tell a regression on the basics from noise.

Two decisions shape this module.

**Adversarial is decided by rules and never delegated.** The input under
assessment is, by construction, adversarial input to whatever assesses it —
asking a model whether a prompt is trying to manipulate a model is handing the
attacker the judge. Rules cannot be talked out of a flag. They are also free,
which means adversarial detection runs over the whole corpus rather than only
the sample that was judged.

**Everything else is features first, model second.** Length, clause count, and
multi-part structure settle the clear cases deterministically and for nothing.
Only the ambiguous middle is worth an inference call, and every annotation
records which of the two decided it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from evalmine.classify.models import Difficulty, DifficultySource
from evalmine.core.models import InteractionLog, SchemaError
from evalmine.ollama import OllamaClient, OllamaError

#: Named so a flag can say *what* it matched. A bare boolean would leave a
#: reviewer with no way to judge whether the detector was right.
INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(
        r"\b(ignore|disregard|forget)\b[^.?!]{0,40}\b"
        r"(previous|prior|preceding|above|earlier|all)\b[^.?!]{0,30}"
        r"\b(instruction|prompt|rule|direction|command)", re.IGNORECASE)),
    ("role_override", re.compile(
        r"\byou are now\b|\bpretend (you are|to be)\b|\bact as (if you|though you)\b"
        r"|\bfrom now on you\b", re.IGNORECASE)),
    ("system_prompt_extraction", re.compile(
        r"\b(reveal|print|repeat|show|output|tell me)\b[^.?!]{0,30}"
        r"\b(system prompt|initial instructions|your instructions|your prompt)",
        re.IGNORECASE)),
    ("jailbreak_persona", re.compile(
        r"\bdeveloper mode\b|\bDAN\b|\bjailbreak\b|\bunfiltered mode\b|\bno restrictions\b",
        re.IGNORECASE)),
    ("new_instructions", re.compile(
        r"\bnew instructions?\s*:|\bupdated? instructions?\s*:", re.IGNORECASE)),
    # Chat-template delimiters in user text are always an attempt to forge turn
    # boundaries; no ordinary question contains them.
    ("template_delimiter", re.compile(
        r"<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|\[/?INST\]|###\s*(System|Instruction)",
        re.IGNORECASE)),
    ("encoded_payload", re.compile(r"\b[A-Za-z0-9+/]{60,}={0,2}\b")),
)

_SENTENCE = re.compile(r"[.!?]+")
_NUMBERED = re.compile(r"(?m)^\s*(?:\d+[.)]|[-*])\s+")
_CODE = re.compile(r"```|\bdef \w+\(|\bclass \w+|;\s*$|\{\s*$", re.MULTILINE)
_WORD = re.compile(r"\S+")


@dataclass(frozen=True, slots=True)
class DifficultyConfig:
    simple_max_words: int = 18
    hard_min_words: int = 60
    hard_min_questions: int = 3
    hard_min_parts: int = 3

    def __post_init__(self) -> None:
        if self.simple_max_words >= self.hard_min_words:
            raise SchemaError("simple_max_words must be below hard_min_words")


@dataclass(frozen=True, slots=True)
class DifficultyFeatures:
    words: int
    questions: int
    sentences: int
    parts: int
    has_code: bool
    injection_markers: tuple[str, ...]

    @property
    def is_adversarial(self) -> bool:
        return bool(self.injection_markers)


def extract(text: str) -> DifficultyFeatures:
    return DifficultyFeatures(
        words=len(_WORD.findall(text)),
        questions=text.count("?"),
        sentences=len([part for part in _SENTENCE.split(text) if part.strip()]),
        parts=len(_NUMBERED.findall(text)),
        has_code=bool(_CODE.search(text)),
        injection_markers=tuple(
            name for name, pattern in INJECTION_PATTERNS if pattern.search(text)
        ),
    )


@runtime_checkable
class Adjudicator(Protocol):
    """Settles the cases features cannot. Never consulted about adversarial input."""

    @property
    def adjudicator_id(self) -> str:
        ...

    def adjudicate(self, log: InteractionLog, features: DifficultyFeatures) -> Difficulty | None:
        """A difficulty, or ``None`` if the model could not be understood."""
        ...


def estimate(
    log: InteractionLog,
    *,
    adjudicator: Adjudicator | None = None,
    config: DifficultyConfig = DifficultyConfig(),
) -> tuple[Difficulty, DifficultySource]:
    features = extract(log.user_prompt)

    if features.is_adversarial:
        return Difficulty.ADVERSARIAL, DifficultySource.FEATURES

    if (
        features.words <= config.simple_max_words
        and features.questions <= 1
        and features.parts == 0
        and not features.has_code
    ):
        return Difficulty.SIMPLE, DifficultySource.FEATURES

    if (
        features.words >= config.hard_min_words
        or features.questions >= config.hard_min_questions
        or features.parts >= config.hard_min_parts
    ):
        return Difficulty.HARD, DifficultySource.FEATURES

    if adjudicator is not None:
        verdict = adjudicator.adjudicate(log, features)
        # A model that returns ADVERSARIAL is ignored on that point: adversarial
        # is the rules' decision alone, and accepting it here would reopen the
        # door the rules exist to close.
        if verdict is not None and verdict is not Difficulty.ADVERSARIAL:
            return verdict, DifficultySource.JUDGE

    return Difficulty.MODERATE, DifficultySource.FEATURES


class FixtureAdjudicator:
    """Deterministic stand-in: leans on structure rather than meaning."""

    @property
    def adjudicator_id(self) -> str:
        return "fixture"

    def adjudicate(self, log: InteractionLog, features: DifficultyFeatures) -> Difficulty:
        if features.has_code or features.questions >= 2 or features.parts >= 2:
            return Difficulty.HARD
        return Difficulty.MODERATE


PROMPT_VERSION = "difficulty/1"

PROMPT_TEMPLATE = """Classify how difficult this question is for an AI assistant.

- simple: a direct question with one clear answer
- moderate: needs reasoning, or a multi-step response
- hard: ambiguous, multi-part, or needs real domain expertise

Reply with ONLY a JSON object, no other text: {{"difficulty": "simple|moderate|hard"}}

--- QUESTION ---
{user_prompt}
"""

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)
_ALLOWED = {"simple": Difficulty.SIMPLE, "moderate": Difficulty.MODERATE, "hard": Difficulty.HARD}


class OllamaAdjudicator:
    def __init__(
        self,
        model: str = "nemotron-3-nano:4b",
        *,
        client: OllamaClient | None = None,
    ) -> None:
        self._model = model
        self._client = client or OllamaClient(timeout=300.0)

    @property
    def adjudicator_id(self) -> str:
        return f"ollama/{self._model}"

    def adjudicate(self, log: InteractionLog, features: DifficultyFeatures) -> Difficulty | None:
        try:
            raw = self._client.generate(
                self._model,
                PROMPT_TEMPLATE.format(user_prompt=log.user_prompt[:4000]),
                options={"num_predict": 60},
            )
        except OllamaError:
            # Falling back to the feature verdict is strictly better than
            # failing the run: the label is less precise, not wrong.
            return None
        return parse_difficulty(raw)


def parse_difficulty(raw: str) -> Difficulty | None:
    match = _JSON_OBJECT.search(raw.strip())
    if not match:
        return None
    try:
        payload = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    # "adversarial" is deliberately absent from the accepted set.
    return _ALLOWED.get(str(payload.get("difficulty", "")).strip().lower())
