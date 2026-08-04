"""Automated eval dataset generator from production LLM logs.

Phase 1 covers the ingestion and normalization layer: a unified log schema, a set
of source adapters, PII redaction applied before storage, content-hash
deduplication, a storage-agnostic repository, and three sampling strategies.
"""

__version__ = "0.1.0"
