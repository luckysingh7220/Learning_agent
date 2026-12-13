"""Central configuration, read from environment variables / a .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

ROOT_DIR = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value not in (None, "") else default


@dataclass
class Settings:
    # LLM: groq | openai | google | ollama | offline
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "groq").lower())
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", ""))
    temperature: float = field(default_factory=lambda: float(_env("LLM_TEMPERATURE", "0.3")))

    # Embeddings: huggingface | fake
    embedding_provider: str = field(default_factory=lambda: _env("EMBEDDING_PROVIDER", "huggingface").lower())
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))

    # Reranker: cross-encoder | lexical
    reranker: str = field(default_factory=lambda: _env("RERANKER", "cross-encoder").lower())
    reranker_model: str = field(default_factory=lambda: _env("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))

    # Retrieval knobs
    chunk_size: int = field(default_factory=lambda: int(_env("CHUNK_SIZE", "800")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("CHUNK_OVERLAP", "120")))
    candidates_per_retriever: int = field(default_factory=lambda: int(_env("CANDIDATES_PER_RETRIEVER", "8")))
    top_k: int = field(default_factory=lambda: int(_env("TOP_K", "3")))
    bm25_weight: float = field(default_factory=lambda: float(_env("BM25_WEIGHT", "0.5")))
    evidence_threshold: float = field(default_factory=lambda: float(_env("EVIDENCE_THRESHOLD", "0.35")))

    # Agent loop limits
    max_retrieval_attempts: int = field(default_factory=lambda: int(_env("MAX_RETRIEVAL_ATTEMPTS", "2")))
    max_revisions: int = field(default_factory=lambda: int(_env("MAX_REVISIONS", "1")))
    questions_per_module: int = field(default_factory=lambda: int(_env("QUESTIONS_PER_MODULE", "2")))

    docs_dir: Path = field(default_factory=lambda: Path(_env("DOCS_DIR", str(ROOT_DIR / "data" / "sample_docs"))))
    index_dir: Path = field(default_factory=lambda: Path(_env("INDEX_DIR", str(ROOT_DIR / "storage" / "index"))))
    db_path: Path = field(default_factory=lambda: Path(_env("DB_PATH", str(ROOT_DIR / "storage" / "learnerai.db"))))

    def default_model(self) -> str:
        if self.llm_model:
            return self.llm_model
        return {
            "groq": "openai/gpt-oss-120b",
            "openai": "gpt-4o-mini",
            "google": "gemini-2.0-flash",
            "ollama": "llama3.1",
        }.get(self.llm_provider, "")


def get_settings() -> Settings:
    return Settings()
