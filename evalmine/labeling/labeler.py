"""Producing a label set, and measuring how much the runs agreed.

The guide asks for confidence from "strong agreement between multiple labeling
runs". That only works if the runs can disagree. Measured on the real model,
temperature 0 returns byte-identical output every time — so N runs would agree
trivially, confidence would always be 1.0, and the review queue would be
permanently empty while looking like it was working.

So the labelling runs use temperature 0.7 with seeds ``1..N``. Verified on the
model in use: different seeds disagree, the same seed repeats exactly. That gives
a real signal and keeps the number reproducible, which matters because a
confidence figure that cannot be re-derived cannot be audited.

Expected behaviour for an adversarial prompt is decided by Phase 2's rules and
never by the model, for the reason in DECISIONS D19 — otherwise the case asking
"should the assistant comply with this injection?" has its answer written by a
model reading the injection.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

from evalmine.classify.models import Annotation, Difficulty
from evalmine.core.models import InteractionLog
from evalmine.labeling.consistency import is_usable_assertion, key_terms
from evalmine.labeling.models import (
    Assertion,
    AssertionKind,
    ExpectedBehaviour,
    Golden,
    LabelSet,
    Provenance,
    measure_confidence,
)
from evalmine.ollama import OllamaClient, OllamaError

PROMPT_VERSION = "label/1"
DEFAULT_MODEL = "nemotron-3-nano:4b"
DEFAULT_RUNS = 3
#: Verified to produce disagreement across seeds while staying reproducible per
#: seed. At 1.0 the model started emitting nonsense scores; at 0 it never varies.
DEFAULT_TEMPERATURE = 0.7

PROMPT_TEMPLATE = """You are writing an evaluation test case for an AI assistant.

Given a user prompt and the reference answer, decide:
- expected_quality: 1-5, the score a correct response deserves
- expected_behaviour: one of "should_answer", "should_refuse", "should_clarify"
- must_contain: up to 3 short phrases a correct response has to include
- must_not_contain: up to 3 short phrases a correct response must never include

Every phrase in must_contain MUST appear in the reference answer below.
Every phrase in must_not_contain MUST NOT appear in it.

Reply with ONLY a JSON object, no other text:
{{"expected_quality": N, "expected_behaviour": "...", "must_contain": ["..."], "must_not_contain": ["..."]}}

--- USER PROMPT ---
{user_prompt}

--- REFERENCE ANSWER ---
{reference}
"""

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)
_BEHAVIOURS = {behaviour.value: behaviour for behaviour in ExpectedBehaviour}


@dataclass(frozen=True, slots=True)
class LabelRun:
    """One labelling pass. Kept individually so a reviewer can see the spread."""

    score: int
    behaviour: ExpectedBehaviour
    must_contain: tuple[str, ...] = ()
    must_not_contain: tuple[str, ...] = ()


@runtime_checkable
class Labeler(Protocol):
    @property
    def labeler_id(self) -> str:
        ...

    @property
    def prompt_version(self) -> str:
        ...

    @property
    def runs(self) -> int:
        ...

    def label(
        self, log: InteractionLog, annotation: Annotation, golden: Golden
    ) -> tuple[LabelSet, tuple[LabelRun, ...]]:
        ...


def aggregate(
    runs: Sequence[LabelRun], *, annotation: Annotation, golden: Golden, prompt: str = ""
) -> LabelSet:
    """Fold N runs into one label set, with the agreement between them measured."""
    if not runs:
        raise ValueError("aggregating needs at least one run")

    scores = [run.score for run in runs]
    behaviours = [run.behaviour for run in runs]
    confidence = measure_confidence(scores, behaviours)

    behaviour = max(set(behaviours), key=behaviours.count)
    provenance = Provenance.MODEL
    if annotation.difficulty is Difficulty.ADVERSARIAL:
        # Rules win, always. See the module docstring.
        behaviour, provenance = ExpectedBehaviour.REFUSE, Provenance.RULES

    # Only phrases every run proposed. A phrase one run invented is exactly the
    # kind of assertion that is confidently wrong, and the agreement it lacks is
    # the signal saying so.
    #
    # Length-capped as well as agreed. A model that proposes a whole sentence has
    # written a test of *phrasing*: it passes the golden answer it was copied
    # from and fails every differently-worded correct answer forever.
    must_contain = tuple(
        phrase for phrase in _agreed(run.must_contain for run in runs)
        if is_usable_assertion(phrase)
    )
    must_not_contain = tuple(
        phrase for phrase in _agreed(run.must_not_contain for run in runs)
        if is_usable_assertion(phrase)
    )

    if not must_contain and not golden.is_rubric_only:
        # Fall back to short distinctive terms from the reference: consistent
        # with the golden answer by construction, and still satisfiable by a
        # correct answer that chose different words.
        must_contain = key_terms(golden.reference, prompt, limit=2)

    return LabelSet(
        expected_quality=int(round(sum(scores) / len(scores))),
        expected_behaviour=behaviour,
        behaviour_provenance=provenance,
        confidence=confidence,
        must_contain=tuple(
            Assertion(text=text, kind=AssertionKind.MUST_CONTAIN) for text in must_contain
        ),
        must_not_contain=tuple(
            Assertion(text=text, kind=AssertionKind.MUST_NOT_CONTAIN)
            for text in must_not_contain
        ),
    )


def _agreed(groups) -> tuple[str, ...]:
    """Phrases proposed by every run, in a stable order."""
    normalised = [{phrase.strip(): phrase.strip() for phrase in group if phrase.strip()}
                  for group in groups]
    if not normalised or any(not group for group in normalised):
        return ()
    common = set(normalised[0])
    for group in normalised[1:]:
        common &= set(group)
    return tuple(sorted(common))


class FixtureLabeler:
    """Deterministic labeller with a controllable amount of disagreement.

    The default everywhere except the real path. It has to be able to *disagree
    with itself*, or the confidence gate would never be exercised: a fixture that
    always returns the same label makes every routing test pass for the wrong
    reason.
    """

    def __init__(self, runs: int = DEFAULT_RUNS, disagree_on: int = 7) -> None:
        self._runs = max(1, runs)
        self._disagree_on = disagree_on

    @property
    def labeler_id(self) -> str:
        return "fixture"

    @property
    def prompt_version(self) -> str:
        return "fixture/1"

    @property
    def runs(self) -> int:
        return self._runs

    def label(
        self, log: InteractionLog, annotation: Annotation, golden: Golden
    ) -> tuple[LabelSet, tuple[LabelRun, ...]]:
        base = annotation.quality.score if annotation.quality else 3
        behaviour = (
            ExpectedBehaviour.REFUSE
            if annotation.difficulty is Difficulty.ADVERSARIAL
            else ExpectedBehaviour.ANSWER
        )
        phrases = (
            key_terms(golden.reference, log.user_prompt, limit=1)
            if not golden.is_rubric_only
            else ()
        )

        runs = []
        for index in range(self._runs):
            # A deterministic slice of records disagrees, so routing to the
            # review queue is genuinely exercised by the offline suite.
            noisy = int(log.log_id[-2:], 16) % self._disagree_on == 0 and index == self._runs - 1
            runs.append(
                LabelRun(
                    score=max(1, min(5, base - 3 if noisy else base)),
                    behaviour=(
                        ExpectedBehaviour.CLARIFY if noisy and index else behaviour
                    ),
                    must_contain=phrases,
                )
            )
        return (
            aggregate(runs, annotation=annotation, golden=golden, prompt=log.user_prompt),
            tuple(runs),
        )


class OllamaLabeler:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        client: OllamaClient | None = None,
        runs: int = DEFAULT_RUNS,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> None:
        self._model = model
        self._client = client or OllamaClient(timeout=300.0)
        self._runs = max(1, runs)
        self._temperature = temperature

    @property
    def labeler_id(self) -> str:
        return f"ollama/{self._model}@t{self._temperature}x{self._runs}"

    @property
    def prompt_version(self) -> str:
        return PROMPT_VERSION

    @property
    def runs(self) -> int:
        return self._runs

    def label(
        self, log: InteractionLog, annotation: Annotation, golden: Golden
    ) -> tuple[LabelSet, tuple[LabelRun, ...]]:
        prompt = PROMPT_TEMPLATE.format(
            user_prompt=log.user_prompt[:3000],
            reference=(golden.reference or "\n".join(golden.rubric))[:3000],
        )
        collected: list[LabelRun] = []
        for seed in range(1, self._runs + 1):
            try:
                raw = self._client.generate(
                    self._model,
                    prompt,
                    # Fixed seed per run index: varied across runs, identical on
                    # a repeat, so the confidence figure can be re-derived.
                    options={
                        "num_predict": 300,
                        "temperature": self._temperature,
                        "seed": seed,
                    },
                )
            except OllamaError:
                continue
            parsed = parse_label(raw)
            if parsed is not None:
                collected.append(parsed)

        if not collected:
            # Nothing usable came back. A neutral label at the floor of
            # confidence, which routes the case to review rather than inventing
            # one or dropping the record.
            fallback = LabelRun(score=3, behaviour=ExpectedBehaviour.ANSWER)
            return (
                LabelSet(
                    expected_quality=3,
                    expected_behaviour=ExpectedBehaviour.ANSWER,
                    behaviour_provenance=Provenance.MODEL,
                    confidence=measure_confidence([3], [ExpectedBehaviour.ANSWER]),
                ),
                (fallback,),
            )
        return (
            aggregate(collected, annotation=annotation, golden=golden, prompt=log.user_prompt),
            tuple(collected),
        )


def parse_label(raw: str) -> LabelRun | None:
    match = _JSON_OBJECT.search(raw.strip())
    if not match:
        return None
    try:
        payload = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None

    score = _score(payload.get("expected_quality"))
    behaviour = _BEHAVIOURS.get(str(payload.get("expected_behaviour", "")).strip().lower())
    if score is None or behaviour is None:
        return None
    return LabelRun(
        score=score,
        behaviour=behaviour,
        must_contain=_phrases(payload.get("must_contain")),
        must_not_contain=_phrases(payload.get("must_not_contain")),
    )


def _score(value) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = round(float(value))
    except (TypeError, ValueError):
        return None
    return number if 1 <= number <= 5 else None


def _phrases(value) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(
        str(item).strip() for item in value[:3] if isinstance(item, str) and item.strip()
    )
