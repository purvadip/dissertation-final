"""Runtime settings. Every value can be overridden with an environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


@dataclass(frozen=True)
class Settings:
    # Legislative corpus: plain-text FTA / Ministry of Finance publications.
    corpus_dir: Path = field(default_factory=lambda: Path(_env("CTRAG_CORPUS_DIR", str(REPO_ROOT / "data" / "corpus"))))
    # Where the embedded index is cached between runs.
    cache_dir: Path = field(default_factory=lambda: Path(_env("CTRAG_CACHE_DIR", str(REPO_ROOT / ".cache"))))
    # Sentence-transformers model, or "hashing" for a dependency-free embedder (tests / CI).
    embedding_model: str = field(default_factory=lambda: _env("CTRAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    # 400-word chunks with an 80-word overlap, so a rule or figure near a
    # boundary is not cut in half and lost to retrieval.
    chunk_size: int = field(default_factory=lambda: int(_env("CTRAG_CHUNK_SIZE", "400")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CTRAG_CHUNK_OVERLAP", "80")))
    top_k: int = field(default_factory=lambda: int(_env("CTRAG_TOP_K", "5")))
    # Which model writes the answer: "claude", "openai", or "auto" (Claude if
    # ANTHROPIC_API_KEY is set, otherwise OpenAI). Keys come from the environment, never from source.
    llm_provider: str = field(default_factory=lambda: _env("CTRAG_LLM_PROVIDER", "auto").lower())
    # Claude (the live demo).
    claude_model: str = field(default_factory=lambda: _env("CLAUDE_MODEL", "claude-opus-5-6"))
    claude_effort: str = field(default_factory=lambda: _env("CLAUDE_EFFORT", "medium"))
    # OpenAI (the model evaluated in the dissertation).
    llm_model: str = field(default_factory=lambda: _env("OPENAI_MODEL", "gpt-4o-mini"))
    results_dir: Path = field(default_factory=lambda: Path(_env("CTRAG_RESULTS_DIR", str(REPO_ROOT / "results"))))


def _real_key(value: str | None) -> str | None:
    key = (value or "").strip()
    if not key or key.lower().startswith(("your", "sk-xxx", "<")):
        return None
    return key


def openai_api_key() -> str | None:
    """Return the OpenAI key from the environment, or None if it is unset or a placeholder."""
    return _real_key(os.environ.get("OPENAI_API_KEY"))


def anthropic_api_key() -> str | None:
    """Return the Claude API key from the environment, or None if it is unset or a placeholder."""
    return _real_key(os.environ.get("ANTHROPIC_API_KEY"))
