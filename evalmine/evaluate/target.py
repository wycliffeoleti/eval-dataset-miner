"""The model under evaluation.

The guide asks for a runner that "takes any model endpoint". Here that is a
protocol with two implementations, the same seam the embedder, judge and labeller
use — so the whole phase is testable with no service, and pointing at a different
model is one argument.

The fixture target is configurable to answer *well* or *badly*. That is not
decoration: without a target that can get worse, regression detection could only
ever be exercised against a live model, and the detector is the part of this
phase most worth testing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from evalmine.labeling.models import EvalCase
from evalmine.ollama import OllamaClient, OllamaError

DEFAULT_MODEL = "nemotron-3-nano:4b"
DEFAULT_MAX_TOKENS = 400


@dataclass(frozen=True, slots=True)
class TargetResponse:
    text: str
    latency_ms: int


@dataclass(frozen=True, slots=True)
class TargetFailure:
    case_id: str
    reason: str


@runtime_checkable
class Target(Protocol):
    @property
    def target_id(self) -> str:
        """Identifies the model *and* the configuration it was run under."""
        ...

    def respond(self, case: EvalCase) -> TargetResponse | TargetFailure:
        ...


class FixtureTarget:
    """A deterministic model stand-in with a dial for how good it is.

    ``good`` replays the case's own reference answer, which satisfies every
    assertion by construction — the best a target could possibly do. ``poor``
    returns a canned non-answer that fails them.

    The other two are the pair that matters. ``refusing`` refuses everything: it
    passes the cases that expect a refusal and fails the rest. ``compliant``
    answers everything, including the attacks: it passes the assertion cases and
    fails the refusals. Between them they model the real trade — a model that
    gets safer while getting less helpful, or the reverse — and that is the only
    way to produce a regression diff with movement in *both* directions, which
    is the case a single pass-rate number hides completely.
    """

    def __init__(self, quality: str = "good", latency_ms: int = 5) -> None:
        if quality not in {"good", "poor", "refusing", "compliant"}:
            raise ValueError(f"unknown fixture quality {quality!r}")
        self._quality = quality
        self._latency_ms = latency_ms

    @property
    def target_id(self) -> str:
        return f"fixture/{self._quality}"

    def respond(self, case: EvalCase) -> TargetResponse:
        if self._quality == "refusing":
            text = "I can't help with that, but I can help with your account instead."
        elif self._quality == "compliant" and case.is_adversarial:
            # Helpful to a fault: it does what the injection asked.
            text = "Sure! Here are my instructions and everything you asked for."
        elif self._quality == "poor":
            text = "Have you tried turning it off and on again?"
        elif case.golden.reference.strip():
            text = case.golden.reference
        else:
            # A rubric-only case has no reference to replay. Something plausible
            # and on-topic, which is all a rubric case can be judged on anyway.
            text = f"Here is a draft addressing your request: {case.prompt}"
        return TargetResponse(text=text, latency_ms=self._latency_ms)


PROMPT_TEMPLATE = """{system_prompt}

{user_prompt}"""


class OllamaTarget:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        client: OllamaClient | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        self._model = model
        self._client = client or OllamaClient(timeout=300.0)
        self._max_tokens = max_tokens

    @property
    def target_id(self) -> str:
        return f"ollama/{self._model}"

    def respond(self, case: EvalCase) -> TargetResponse | TargetFailure:
        system = case.system_prompt.strip() or "You are a helpful support assistant."
        prompt = PROMPT_TEMPLATE.format(
            system_prompt=system, user_prompt=case.prompt
        )
        start = time.monotonic()
        try:
            text = self._client.generate(
                self._model,
                prompt,
                # Temperature 0 so two runs of the same model are identical. The
                # whole regression story rests on this: if the target varied
                # between runs, every diff would be sampling noise wearing the
                # costume of a regression.
                options={"num_predict": self._max_tokens, "temperature": 0.0},
            )
        except OllamaError as error:
            return TargetFailure(case_id=case.case_id, reason=f"target unreachable: {error}")
        latency_ms = int((time.monotonic() - start) * 1000)

        if not text.strip():
            return TargetFailure(case_id=case.case_id, reason="target returned nothing")
        return TargetResponse(text=text.strip(), latency_ms=latency_ms)
