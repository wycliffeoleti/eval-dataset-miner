"""Content-addressed identity for an interaction.

The fingerprint answers one question: *is this the same interaction I have
already stored?* It hashes only the fields that decide that — the call site, the
model, and the text on both sides — and deliberately excludes timestamp,
latency, token counts, session, and source file. Those change every time a log
is re-exported, and if any of them entered the hash a nightly re-ingest would
duplicate the entire corpus every night.

This is exact-duplicate detection. Near-duplicate detection against existing eval
cases is a separate, later concern that uses embeddings and a cosine threshold;
it is not what this module does, and folding case or stemming here would quietly
merge two genuinely different prompts.
"""

from __future__ import annotations

import hashlib
import unicodedata

from evalmine.core.models import InteractionLog

# Part of the hash input, so changing the algorithm re-keys every record instead
# of minting new digests inside the old scheme's namespace.
FINGERPRINT_VERSION = "fp1"


def canonical_text(value: str) -> str:
    """Reduce text to the form two copies of the same log agree on.

    Unicode is normalized to NFC so a precomposed "é" and a decomposed one hash
    alike, and whitespace runs collapse so a log re-exported with CRLF endings or
    re-wrapped by a formatter is still recognised as the same log. Case is
    preserved.
    """
    return " ".join(unicodedata.normalize("NFC", value).split())


def fingerprint(
    *,
    feature: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    response_text: str,
) -> str:
    digest = hashlib.sha256()
    for part in (
        FINGERPRINT_VERSION,
        canonical_text(feature),
        canonical_text(model),
        canonical_text(system_prompt),
        canonical_text(user_prompt),
        canonical_text(response_text),
    ):
        encoded = part.encode("utf-8")
        # Length-prefixed rather than delimiter-joined: without this, content can
        # shift across a field boundary and two different records collide
        # (feature="ab", model="c" would hash the same as feature="a", model="bc").
        digest.update(f"{len(encoded)}:".encode("ascii"))
        digest.update(encoded)
    return digest.hexdigest()


def fingerprint_of(log: InteractionLog) -> str:
    return fingerprint(
        feature=log.feature,
        model=log.model,
        system_prompt=log.system_prompt,
        user_prompt=log.user_prompt,
        response_text=log.response_text,
    )
