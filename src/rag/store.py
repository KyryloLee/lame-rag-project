"""DuckDB persistence with a VSS HNSW cosine index for chunk embeddings."""

from __future__ import annotations

import hashlib
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from rag.types import IngestStats

INDEX_NAME = "idx_chunks_embedding"


class VectorStore:
    """DuckDB-backed document/chunk store; embeddings live in FLOAT[dim] columns."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._con: duckdb.DuckDBPyConnection | None = None

    def _connect(self) -> duckdb.DuckDBPyConnection:
        if self._con is None:
            con = duckdb.connect(str(self.db_path))
            con.execute("PRAGMA threads=1")  # deterministic ordering / sums
            self._load_vss(con)
            self._con = con
        return self._con

    def _session(self):
        """Use the cached connection without closing it (DuckDB's `with` closes)."""
        return nullcontext(self._connect())

    def close(self) -> None:
        if self._con is not None:
            self._con.close()
            self._con = None

    @staticmethod
    def _load_vss(con: duckdb.DuckDBPyConnection) -> None:
        """Load the VSS extension, installing it once on first use."""
        try:
            con.execute("LOAD vss")
        except duckdb.IOException as exc:
            if "Install it first" not in str(exc):
                raise RuntimeError(f"Could not load DuckDB VSS extension: {exc}") from exc
            try:
                con.execute("INSTALL vss")
            except Exception as install_exc:
                raise RuntimeError(
                    "DuckDB VSS extension is missing and could not be downloaded "
                    f"(requires network on first use): {install_exc}"
                ) from install_exc
            con.execute("LOAD vss")
        # Persistent HNSW indexes are opt-in in DuckDB 2.0.x.
        con.execute("SET hnsw_enable_experimental_persistence = true")

    @staticmethod
    def _create_tables(con: duckdb.DuckDBPyConnection, dim: int) -> None:
        con.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                doc_id VARCHAR PRIMARY KEY,
                source VARCHAR UNIQUE NOT NULL,
                file_type VARCHAR NOT NULL,
                content_sha256 VARCHAR NOT NULL,
                ingested_at VARCHAR NOT NULL
            )
        """)
        con.execute(f"""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id VARCHAR PRIMARY KEY,
                doc_id VARCHAR NOT NULL,
                chunk_index INTEGER NOT NULL,
                text VARCHAR NOT NULL,
                embedding FLOAT[{dim}] NOT NULL,
                UNIQUE(doc_id, chunk_index)
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS meta (
                key VARCHAR PRIMARY KEY,
                value VARCHAR NOT NULL
            )
        """)

    def _prepare(self, con: duckdb.DuckDBPyConnection) -> dict[str, str]:
        con.execute("""
            CREATE TABLE IF NOT EXISTS meta (key VARCHAR PRIMARY KEY, value VARCHAR NOT NULL)
        """)
        meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
        dim = int(meta.get("embedding_dim", 0))
        if dim:
            self._create_tables(con, dim)
        return meta

    def _invalidate_index(self, con: duckdb.DuckDBPyConnection) -> None:
        """Drop the index on writes; the next search rebuilds it once over all chunks."""
        con.execute(f"DROP INDEX IF EXISTS {INDEX_NAME}")

    def _ensure_index(self, con: duckdb.DuckDBPyConnection) -> None:
        exists = con.execute(
            "SELECT 1 FROM duckdb_indexes() WHERE index_name = ?", [INDEX_NAME]
        ).fetchone()
        if exists:
            return
        if con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] > 0:
            con.execute(
                f"CREATE INDEX {INDEX_NAME} ON chunks USING HNSW (embedding) "
                "WITH (metric = 'cosine')"
            )

    def check_model(self, model_name: str, dim: int) -> None:
        with self._session() as con:
            con.execute("""
                CREATE TABLE IF NOT EXISTS meta (key VARCHAR PRIMARY KEY, value VARCHAR NOT NULL)
            """)
            rows = dict(con.execute("SELECT key, value FROM meta").fetchall())
            if not rows:
                con.execute("INSERT INTO meta(key, value) VALUES ('embedding_model', ?)", [model_name])
                con.execute("INSERT INTO meta(key, value) VALUES ('embedding_dim', ?)", [str(dim)])
                self._create_tables(con, dim)
                return
            existing_model = rows.get("embedding_model")
            existing_dim = rows.get("embedding_dim")
            if existing_model != model_name or existing_dim != str(dim):
                raise RuntimeError(
                    f"RAG index was built with {existing_model} (dim {existing_dim}); "
                    f"cannot use {model_name} (dim {dim}). Run `rag ingest --rebuild`."
                )
            self._create_tables(con, dim)

    @staticmethod
    def doc_id(source: str) -> str:
        return hashlib.sha256(source.encode("utf-8")).hexdigest()[:32]

    @staticmethod
    def chunk_id(doc_id: str, index: int) -> str:
        return hashlib.sha256(f"{doc_id}:{index}".encode("utf-8")).hexdigest()[:32]

    def is_unchanged(self, source: str, content_sha256: str) -> tuple[bool, int]:
        with self._session() as con:
            meta = self._prepare(con)
            if not meta.get("embedding_dim"):
                return False, 0
            row = con.execute(
                "SELECT d.content_sha256, COUNT(c.chunk_id) "
                "FROM documents d LEFT JOIN chunks c USING (doc_id) "
                "WHERE d.source = ? GROUP BY d.content_sha256",
                [source],
            ).fetchone()
        if row is None or row[0] != content_sha256:
            return False, 0
        return True, int(row[1])

    def upsert_document(
        self,
        source: str,
        file_type: str,
        content_sha256: str,
        chunks: list[str],
        embeddings: np.ndarray,
        model_name: str,
        dim: int,
    ) -> IngestStats:
        self.check_model(model_name, dim)
        unchanged, n = self.is_unchanged(source, content_sha256)
        if unchanged:
            return IngestStats(source=source, chunks=n, skipped=True)
        if embeddings.shape != (len(chunks), dim):
            raise ValueError(f"Embeddings shape {embeddings.shape} != ({len(chunks)}, {dim})")

        doc_id = self.doc_id(source)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        rows = [
            (
                self.chunk_id(doc_id, i), doc_id, i, text,
                np.asarray(embeddings[i], dtype=np.float32).tolist(),
            )
            for i, text in enumerate(chunks)
        ]
        with self._session() as con:
            self._prepare(con)
            con.begin()
            try:
                old = con.execute(
                    "SELECT COUNT(*) FROM chunks WHERE doc_id = ?", [doc_id]
                ).fetchone()[0]
                # No FK cascade in DuckDB; delete child rows explicitly before the parent.
                con.execute("DELETE FROM chunks WHERE doc_id = ?", [doc_id])
                con.execute("DELETE FROM documents WHERE doc_id = ?", [doc_id])
                con.execute(
                    "INSERT INTO documents(doc_id, source, file_type, content_sha256, ingested_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [doc_id, source, file_type, content_sha256, now],
                )
                con.executemany(
                    "INSERT INTO chunks(chunk_id, doc_id, chunk_index, text, embedding) "
                    "VALUES (?, ?, ?, ?, ?)",
                    rows,
                )
                self._invalidate_index(con)
                con.commit()
            except Exception:
                con.rollback()
                raise
        return IngestStats(source=source, chunks=len(chunks), skipped=False, old_chunks=old)

    def search(self, vector: np.ndarray, k: int) -> list[dict[str, Any]]:
        """Cosine top-k via DuckDB VSS HNSW index (canonical ORDER BY triggers index scan)."""
        with self._session() as con:
            meta = self._prepare(con)
            dim = int(meta.get("embedding_dim", 0))
            if not dim or k <= 0:
                return []
            self._ensure_index(con)
            q = np.asarray(vector, dtype=np.float32).ravel().tolist()
            con.execute("SET hnsw_ef_search = ?", [max(64, k * 4)])
            # The inner CTE uses the exact HNSW pattern DuckDB's planner recognizes:
            # ORDER BY array_cosine_distance(embedding, ?::FLOAT[dim]) ASC LIMIT k.
            rows = con.execute(f"""
                WITH top_ids AS (
                    SELECT chunk_id FROM chunks
                    ORDER BY array_cosine_distance(embedding, ?::FLOAT[{dim}]) ASC
                    LIMIT ?
                )
                SELECT c.chunk_id, c.chunk_index, c.text, c.doc_id, d.source,
                       1 - array_cosine_distance(c.embedding, ?::FLOAT[{dim}]) AS score
                FROM top_ids t
                JOIN chunks c USING (chunk_id)
                JOIN documents d USING (doc_id)
                ORDER BY score DESC, c.chunk_index ASC
            """, [q, k, q]).fetchall()
        return [
            {
                "chunk_id": r[0], "chunk_index": r[1], "text": r[2],
                "doc_id": r[3], "source": r[4], "score": float(r[5]),
            }
            for r in rows
        ]

    def reset(self) -> None:
        with self._session() as con:
            con.execute(f"DROP INDEX IF EXISTS {INDEX_NAME}")
            con.execute("DROP TABLE IF EXISTS chunks")
            con.execute("DROP TABLE IF EXISTS documents")
            # Keep meta so the embedding model/dim pin survives a rebuild.

    def sources(self) -> list[str]:
        with self._session() as con:
            meta = self._prepare(con)
            if not meta.get("embedding_dim"):
                return []
            return [
                r[0] for r in con.execute("SELECT source FROM documents ORDER BY source").fetchall()
            ]

    def stats(self) -> dict[str, Any]:
        with self._session() as con:
            meta = self._prepare(con)
            docs = chunks = 0
            if meta.get("embedding_dim"):
                docs, chunks = con.execute(
                    "SELECT (SELECT COUNT(*) FROM documents), (SELECT COUNT(*) FROM chunks)"
                ).fetchone()
            return {
                "documents": docs,
                "chunks": chunks,
                "model": meta.get("embedding_model", ""),
                "dim": int(meta.get("embedding_dim", 0)),
                "db_path": str(self.db_path),
                "index": "hnsw_cosine",
            }
