"""Application settings, loaded from environment variables / a `.env` file.

All tunable values live here so nothing is hard-coded elsewhere in the code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

VALID_PROVIDERS = {"auto", "anthropic", "ollama"}
VALID_EMBEDDING_PROVIDERS = {"huggingface", "ollama"}
VALID_EFFORTS = {"low", "medium", "high", "xhigh", "max"}


def _str(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


def _int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}") from exc


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _path(name: str, default: str) -> Path:
    path = Path(_str(name, default))
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    # LLM
    llm_provider: str
    anthropic_model: str
    anthropic_effort: str
    anthropic_max_tokens: int
    anthropic_server_fallback: bool
    ollama_base_url: str
    ollama_model: str
    ollama_temperature: float

    # Embeddings / reranking
    embedding_provider: str
    embedding_model: str
    ollama_embedding_model: str
    reranker_model: str

    # Storage
    docs_dir: Path
    vector_db_dir: Path
    collection_name: str

    # Chunking
    chunk_size: int
    chunk_overlap: int

    # Retrieval
    vector_top_k: int
    bm25_top_k: int
    rrf_k: int
    rerank_top_n: int
    rerank_min_score: float

    # Memory
    memory_turns: int

    # Logging
    log_level: str
    log_file: Path

    def validate(self) -> None:
        if self.llm_provider not in VALID_PROVIDERS:
            raise ValueError(f"LLM_PROVIDER must be one of {sorted(VALID_PROVIDERS)}")
        if self.embedding_provider not in VALID_EMBEDDING_PROVIDERS:
            raise ValueError(f"EMBEDDING_PROVIDER must be one of {sorted(VALID_EMBEDDING_PROVIDERS)}")
        if self.anthropic_effort not in VALID_EFFORTS:
            raise ValueError(f"ANTHROPIC_EFFORT must be one of {sorted(VALID_EFFORTS)}")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if min(self.vector_top_k, self.bm25_top_k, self.rerank_top_n) < 1:
            raise ValueError("Top-k / top-n values must be at least 1")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings(
        llm_provider=_str("LLM_PROVIDER", "auto").lower(),
        anthropic_model=_str("ANTHROPIC_MODEL", "claude-opus-5-5"),
        anthropic_effort=_str("ANTHROPIC_EFFORT", "medium").lower(),
        anthropic_max_tokens=_int("ANTHROPIC_MAX_TOKENS", 4096),
        anthropic_server_fallback=_bool("ANTHROPIC_SERVER_FALLBACK", True),
        ollama_base_url=_str("OLLAMA_BASE_URL", "http://localhost:11434"),
        ollama_model=_str("OLLAMA_MODEL", "llama3.1:8b"),
        ollama_temperature=_float("OLLAMA_TEMPERATURE", 0.1),
        embedding_provider=_str("EMBEDDING_PROVIDER", "huggingface").lower(),
        embedding_model=_str("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        ollama_embedding_model=_str("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
        reranker_model=_str("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        docs_dir=_path("DOCS_DIR", "data/documents"),
        vector_db_dir=_path("VECTOR_DB_DIR", "vector_db"),
        collection_name=_str("COLLECTION_NAME", "employee_kb"),
        chunk_size=_int("CHUNK_SIZE", 800),
        chunk_overlap=_int("CHUNK_OVERLAP", 120),
        vector_top_k=_int("VECTOR_TOP_K", 10),
        bm25_top_k=_int("BM25_TOP_K", 10),
        rrf_k=_int("RRF_K", 60),
        rerank_top_n=_int("RERANK_TOP_N", 4),
        rerank_min_score=_float("RERANK_MIN_SCORE", 0.05),
        memory_turns=_int("MEMORY_TURNS", 6),
        log_level=_str("LOG_LEVEL", "INFO").upper(),
        log_file=_path("LOG_FILE", "logs/app.log"),
    )
    settings.validate()
    return settings
