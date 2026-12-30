"""Environment-backed settings, loaded from .env with safe defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    # LLM
    llm_backend: str = "groq"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"
    groq_reasoning_effort: str = "low"
    llm_fallback: str = ""
    opencode_model: str = "deepseek-v4.1-flash-free"
    opencode_cli_path: str = ""

    # RAG
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    rag_db_path: str = "data/index/rag.duckdb"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    rag_top_k: int = 4

    # DWH
    dwh_root: str = "data/lake"
    dwh_catalog_db: str = "data/dwh_catalog.duckdb"
    duckdb_memory_limit: str = "1GB"

    def path(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else ROOT / p


def load_settings(env_file: Path | None = None) -> Settings:
    load_dotenv(env_file or (ROOT / ".env"), override=False)

    def env(name: str, default: str = "") -> str:
        return os.environ.get(name, default)

    return Settings(
        llm_backend=env("LLM_BACKEND", "groq").strip().lower(),
        groq_api_key=env("GROQ_API_KEY").strip(),
        groq_model=env("GROQ_MODEL", "openai/gpt-oss-20b").strip(),
        groq_reasoning_effort=env("GROQ_REASONING_EFFORT", "low").strip().lower(),
        llm_fallback=env("LLM_FALLBACK").strip().lower(),
        opencode_model=env("OPENCODE_MODEL", "deepseek-v4.1-flash-free").strip(),
        opencode_cli_path=env("OPENCODE_CLI_PATH").strip(),
        embedding_model=env("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip(),
        rag_db_path=env("RAG_DB_PATH", "data/index/rag.duckdb").strip(),
        chunk_size=int(env("CHUNK_SIZE", "1000")),
        chunk_overlap=int(env("CHUNK_OVERLAP", "150")),
        rag_top_k=int(env("RAG_TOP_K", "4")),
        dwh_root=env("DWH_ROOT", "data/lake").strip(),
        dwh_catalog_db=env("DWH_CATALOG_DB", "data/dwh_catalog.duckdb").strip(),
        duckdb_memory_limit=env("DUCKDB_MEMORY_LIMIT", "1GB").strip(),
    )
