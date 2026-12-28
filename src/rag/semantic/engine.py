"""Execute validated SemanticQuery objects on the read-only DuckDB catalog."""

from __future__ import annotations

import time

from rag.config import Settings
from rag.dwh.connection import connect_read
from rag.dwh.paths import read_manifest
from rag.semantic.compiler import compile_query
from rag.semantic.model import MODEL_PATH, ModelRegistry, load_model
from rag.semantic.query import SemanticQuery, validate
from rag.types import QueryResult


class SemanticLayer:
    def __init__(self, settings: Settings, registry: ModelRegistry | None = None):
        self.settings = settings
        self.registry = registry or load_model(MODEL_PATH)

    def execute(self, query: SemanticQuery | dict) -> QueryResult:
        if isinstance(query, dict):
            q = SemanticQuery.from_dict(query, self.registry)
        else:
            validate(query, self.registry)
            q = query
        compiled = compile_query(q, self.registry)
        con = connect_read(
            self.settings.path(self.settings.dwh_catalog_db),
            self.settings.duckdb_memory_limit,
        )
        try:
            t0 = time.perf_counter()
            cur = con.execute(compiled.sql, compiled.params)
            columns = [d[0] for d in cur.description]
            rows = cur.fetchall()
            elapsed_ms = (time.perf_counter() - t0) * 1000
        finally:
            con.close()
        manifest = read_manifest(self.settings)
        return QueryResult(
            columns=columns,
            rows=rows,
            sql=compiled.display_sql,
            tables=[self.registry.datasets[f].table for f in compiled.facts],
            build_id=manifest.get("build_id", ""),
            built_at=manifest.get("built_at", ""),
            elapsed_ms=round(elapsed_ms, 2),
            truncated=len(rows) >= q.limit,
        )
