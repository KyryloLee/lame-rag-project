"""SQLite persistence for documents, chunk text, and float32 embedding BLOBs."""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from rag.types import IngestStats


class VectorStore:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path)
        con.execute("PRAGMA foreign_keys = ON")
        return con

    def _init_schema(self) -> None:
        with self._connect() as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    source TEXT UNIQUE NOT NULL,
                    file_type TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    ingested_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    dim INTEGER NOT NULL,
                    UNIQUE(doc_id, chunk_index)
                );
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
            """)

    def check_model(self, model_name: str, dim: int) -> None:
        with self._connect() as con:
            rows = dict(con.execute("SELECT key, value FROM meta").fetchall())
        if not rows:
            con = self._connect()
            with con:
                con.execute("INSERT INTO meta(key, value) VALUES ('embedding_model', ?)", (model_name,))
                con.execute("INSERT INTO meta(key, value) VALUES ('embedding_dim', ?)", (str(dim),))
            return
        existing_model = rows.get("embedding_model")
        existing_dim = rows.get("embedding_dim")
        if existing_model != model_name or existing_dim != str(dim):
            raise RuntimeError(
                f"RAG index was built with {existing_model} (dim {existing_dim}); "
                f"cannot use {model_name} (dim {dim}). Run `rag ingest --rebuild`."
            )

    @staticmethod
    def doc_id(source: str) -> str:
        return hashlib.sha256(source.encode("utf-8")).hexdigest()[:32]

    @staticmethod
    def chunk_id(doc_id: str, index: int) -> str:
        return hashlib.sha256(f"{doc_id}:{index}".encode("utf-8")).hexdigest()[:32]

    def is_unchanged(self, source: str, content_sha256: str) -> tuple[bool, int]:
        with self._connect() as con:
            row = con.execute(
                "SELECT d.doc_id, d.content_sha256, COUNT(c.chunk_id) "
                "FROM documents d LEFT JOIN chunks c USING (doc_id) "
                "WHERE d.source = ? GROUP BY d.doc_id",
                (source,),
            ).fetchone()
        if row is None:
            return False, 0
        if row[1] != content_sha256:
            return False, 0
        return True, int(row[2])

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
        con = self._connect()
        with con:
            old = con.execute("SELECT COUNT(*) FROM chunks WHERE doc_id = ?", (doc_id,)).fetchone()[0]
            con.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            con.execute(
                "INSERT INTO documents(doc_id, source, file_type, content_sha256, ingested_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (doc_id, source, file_type, content_sha256, now),
            )
            con.executemany(
                "INSERT INTO chunks(chunk_id, doc_id, chunk_index, text, embedding, dim) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        self.chunk_id(doc_id, i), doc_id, i, text,
                        np.asarray(embeddings[i], dtype=np.float32).tobytes(), dim,
                    )
                    for i, text in enumerate(chunks)
                ],
            )
        return IngestStats(source=source, chunks=len(chunks), skipped=False, old_chunks=old)

    def load_all(self) -> tuple[list[dict[str, Any]], np.ndarray]:
        con = self._connect()
        try:
            rows = con.execute(
                "SELECT c.chunk_id, c.chunk_index, c.text, c.embedding, c.dim, d.doc_id, d.source "
                "FROM chunks c JOIN documents d USING (doc_id) "
                "ORDER BY d.source, c.chunk_index"
            ).fetchall()
        finally:
            con.close()
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        meta = [
            {
                "chunk_id": r[0], "chunk_index": r[1], "text": r[2],
                "doc_id": r[5], "source": r[6],
            }
            for r in rows
        ]
        matrix = np.vstack([np.frombuffer(r[3], dtype=np.float32) for r in rows]).astype(np.float32)
        return meta, matrix

    def reset(self) -> None:
        con = self._connect()
        with con:
            con.execute("DELETE FROM chunks")
            con.execute("DELETE FROM documents")

    def sources(self) -> list[str]:
        with self._connect() as con:
            return [r[0] for r in con.execute("SELECT source FROM documents ORDER BY source")]

    def stats(self) -> dict[str, Any]:
        with self._connect() as con:
            docs, chunks = con.execute(
                "SELECT (SELECT COUNT(*) FROM documents), (SELECT COUNT(*) FROM chunks)"
            ).fetchone()
            meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
        return {
            "documents": docs,
            "chunks": chunks,
            "model": meta.get("embedding_model", ""),
            "dim": int(meta.get("embedding_dim", 0)),
            "db_path": str(self.db_path),
        }
