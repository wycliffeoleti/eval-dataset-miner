"""Near-duplicate detection against the existing eval dataset.

A second dedup layer, deliberately unlike the first. Phase 1 removes *exact*
duplicate logs by content hash, which is about not storing the same event twice.
This removes *semantically near* eval cases, which is about not paying to run the
same test twice: a case that restates one already in the set costs inference on
every future eval run and adds no coverage.

Brute force, exact cosine. At the thousands-of-cases scale this operates at, an
approximate index would add a dependency and an extension to buy nothing — and
exactness matters more here than speed, because a false "duplicate" silently
discards a case nobody will ever know was lost.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from evalmine.core.models import SchemaError
from evalmine.embedding.base import cosine_similarity

#: The guide's threshold. High on purpose: discarding a genuinely new case is
#: worse than keeping a near-duplicate, because the loss is invisible.
DEFAULT_THRESHOLD = 0.92


@dataclass(frozen=True, slots=True)
class NearDuplicate:
    case_id: str
    similarity: float


def find_near_duplicate(
    vector: np.ndarray,
    existing: Sequence[tuple[str, np.ndarray]],
    *,
    threshold: float = DEFAULT_THRESHOLD,
) -> NearDuplicate | None:
    """The most similar stored case above the threshold, or ``None``.

    Returns the *closest* match rather than the first one found, so the reported
    similarity is the strongest evidence available rather than an artefact of
    iteration order.
    """
    if not 0.0 < threshold <= 1.0:
        raise SchemaError("threshold must be between 0 and 1")
    best: NearDuplicate | None = None
    for case_id, other in existing:
        if other is None or other.shape != vector.shape:
            # A case embedded by a different model. Not comparable, and comparing
            # anyway would produce a meaningless number rather than an error.
            continue
        similarity = cosine_similarity(vector, other)
        if similarity >= threshold and (best is None or similarity > best.similarity):
            best = NearDuplicate(case_id=case_id, similarity=similarity)
    return best
