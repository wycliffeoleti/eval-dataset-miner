"""A minimal Ollama client over the standard library.

Both the embedder and the judge talk to the same local service, so the transport
lives in one place. It is deliberately `urllib` rather than `httpx` or
`requests`: two endpoints and a JSON body do not justify a dependency, and the
project's runtime dependency list is short enough to be worth keeping that way.

Nothing here retries on a bad *answer* — that is the caller's problem, and the
judge in particular has opinions about it. This retries only on transport
failure, where retrying is unambiguously right.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Sequence

DEFAULT_HOST = "http://127.0.0.1:11434"


class OllamaError(RuntimeError):
    """The service was unreachable, or answered with something unusable."""


class OllamaClient:
    def __init__(
        self,
        host: str = DEFAULT_HOST,
        *,
        timeout: float = 120.0,
        attempts: int = 2,
    ) -> None:
        self._host = host.rstrip("/")
        self._timeout = timeout
        self._attempts = max(1, attempts)

    @property
    def host(self) -> str:
        return self._host

    def available(self) -> bool:
        """Whether the service answers at all. Never raises."""
        try:
            self._get("/api/tags")
        except OllamaError:
            return False
        return True

    def models(self) -> list[str]:
        payload = self._get("/api/tags")
        return [entry["name"] for entry in payload.get("models", [])]

    def embed(self, model: str, inputs: Sequence[str]) -> list[list[float]]:
        if not inputs:
            return []
        payload = self._post("/api/embed", {"model": model, "input": list(inputs)})
        embeddings = payload.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(inputs):
            raise OllamaError(
                f"expected {len(inputs)} embeddings from {model}, got "
                f"{len(embeddings) if isinstance(embeddings, list) else type(embeddings).__name__}"
            )
        return embeddings

    def generate(
        self, model: str, prompt: str, *, options: dict[str, Any] | None = None, think: bool = False
    ) -> str:
        body: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            # Reasoning models otherwise spend the whole token budget thinking
            # and return an empty response. Ignored by models that do not think.
            "think": think,
            "options": {"temperature": 0.0, **(options or {})},
        }
        return str(self._post("/api/generate", body).get("response", ""))

    def _get(self, path: str) -> dict[str, Any]:
        return self._request(urllib.request.Request(f"{self._host}{path}"))

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self._host}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        return self._request(request)

    def _request(self, request: urllib.request.Request) -> dict[str, Any]:
        last: Exception | None = None
        for _ in range(self._attempts):
            try:
                with urllib.request.urlopen(request, timeout=self._timeout) as response:
                    return json.load(response)
            except (urllib.error.URLError, OSError, json.JSONDecodeError) as error:
                last = error
        raise OllamaError(f"{request.full_url} failed: {last}") from last
