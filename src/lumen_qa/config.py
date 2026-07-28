"""Runtime configuration, read once from the environment.

A frozen dataclass so config is immutable after startup and trivial to override
in tests (`dataclasses.replace(cfg, relevance_threshold=...)`). Secrets (the LLM
API key) live in llm.py's provider layer, never here.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from . import rag


def _resolve_data_dir() -> str:
    """Find the KB directory: explicit env wins, else CWD/data (dev + Docker),
    else the repo-root data/ relative to this file (source checkout)."""
    env = os.environ.get("DATA_DIR")
    if env:
        return env
    for candidate in (Path.cwd() / "data", Path(__file__).resolve().parents[2] / "data"):
        if candidate.is_dir():
            return str(candidate)
    return "data"


@dataclass(frozen=True)
class Config:
    data_dir: str
    # Retrieval / guardrail
    relevance_threshold: float = 0.35  # cosine floor; retune per embedding model
    top_k: int = 3
    citation_ratio: float = 0.85
    # Chunking
    max_chunk_chars: int = rag.DEFAULT_MAX_CHUNK_CHARS
    chunk_overlap: int = rag.DEFAULT_CHUNK_OVERLAP
    max_context_chars: int = rag.DEFAULT_MAX_CONTEXT_CHARS
    # API limits
    max_question_chars: int = 2000
    rate_limit_per_min: int = 60
    max_content_bytes: int = 64 * 1024
    # Server
    host: str = "0.0.0.0"
    port: int = 5000

    @classmethod
    def from_env(cls) -> "Config":
        env = os.environ.get
        return cls(
            data_dir=_resolve_data_dir(),
            relevance_threshold=float(env("RELEVANCE_THRESHOLD", "0.35")),
            top_k=int(env("TOP_K", "3")),
            citation_ratio=float(env("CITATION_RATIO", "0.85")),
            max_chunk_chars=int(env("MAX_CHUNK_CHARS", str(rag.DEFAULT_MAX_CHUNK_CHARS))),
            chunk_overlap=int(env("CHUNK_OVERLAP", str(rag.DEFAULT_CHUNK_OVERLAP))),
            max_context_chars=int(env("MAX_CONTEXT_CHARS", str(rag.DEFAULT_MAX_CONTEXT_CHARS))),
            max_question_chars=int(env("MAX_QUESTION_CHARS", "2000")),
            rate_limit_per_min=int(env("RATE_LIMIT_PER_MIN", "60")),
            host=env("HOST", "0.0.0.0"),
            port=int(env("PORT", "5000")),
        )
