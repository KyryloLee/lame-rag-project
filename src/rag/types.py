"""Shared dataclasses passed between RAG, DWH, semantic, and orchestrator layers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ChunkHit:
    source: str
    chunk_index: int
    text: str
    score: float
    doc_id: str = ""
    chunk_id: str = ""


@dataclass(frozen=True)
class IngestStats:
    source: str
    chunks: int
    skipped: bool = False
    old_chunks: int = 0


@dataclass(frozen=True)
class QueryResult:
    columns: list[str]
    rows: list[tuple[Any, ...]]
    sql: str
    tables: list[str] = field(default_factory=list)
    build_id: str = ""
    built_at: str = ""
    elapsed_ms: float = 0.0
    truncated: bool = False

    @property
    def row_count(self) -> int:
        return len(self.rows)


@dataclass(frozen=True)
class RoutePlan:
    route: str
    reason: str = ""
    dwh_question: str = ""
    rag_query: str = ""


@dataclass(frozen=True)
class Answer:
    text: str
    route: str
    sources: list[str] = field(default_factory=list)
    sql: str = ""
    semantic_query: dict[str, Any] | None = None
    tokens: dict[str, int] = field(default_factory=dict)
    llm_backend: str = ""
