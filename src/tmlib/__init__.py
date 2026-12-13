"""Shared toolkit for the telecom intent / RAG project."""

from .config import DATA_PROCESSED, DATA_RAW, ROOT, SEED
from . import data
from .data import (
    build,
    client_turns,
    conversations,
    duplicate_stats,
    inventory,
    messages,
    meta,
    sample_messages,
    taxonomy_frame,
    transcripts,
)
from .lexicons import COMPILED, GOLD_MAP, INTENT_PRIORITY, LEGACY_MAP, TAXONOMY
from .text import normalize_for_template, truncate
from . import labeling, sampling

__all__ = [
    "ROOT",
    "DATA_RAW",
    "DATA_PROCESSED",
    "SEED",
    "build",
    "client_turns",
    "conversations",
    "duplicate_stats",
    "messages",
    "inventory",
    "meta",
    "normalize_for_template",
    "sample_messages",
    "taxonomy_frame",
    "transcripts",
    "truncate",
    "data",
    "labeling",
    "sampling",
    "COMPILED",
    "GOLD_MAP",
    "INTENT_PRIORITY",
    "LEGACY_MAP",
    "TAXONOMY",
]
