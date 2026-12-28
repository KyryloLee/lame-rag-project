"""Pure-text RAG facade: ingest_text(str), .txt file ingest, NumPy retrieval."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np

from rag.chunking import chunk_text
from rag.config import ROOT, Settings
from rag.embeddings import Embedder, FastEmbedEmbedder
from rag.loaders import UnsupportedFileError, extract_text
from rag.retrieval import cosine_similarity, top_k
from rag.store import VectorStore
from rag.types import ChunkHit, IngestStats


def _source_label(path: Path) -> str:
    p = path.resolve()
    try:
        return p.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(p)


class RAGIndex:
    def __init__(self, settings: Settings, store: VectorStore | None = None,
                 embedder: Embedder | None = None):
        self.settings = settings
        self.store = store or VectorStore(settings.path(settings.rag_db_path))
        self.embedder = embedder or FastEmbedEmbedder(settings.embedding_model)
        self.store.check_model(self.embedder.model_name, self.embedder.dim)

    def ingest_text(
        self,
        text: str,
        source: str,
        *,
        file_type: str = "text",
        chunk_size: int | None = None,
        overlap: int | None = None,
    ) -> IngestStats:
        """Core text-only ingestion entry point: accepts a plain str and a source label."""
        size = self.settings.chunk_size if chunk_size is None else chunk_size
        ov = self.settings.chunk_overlap if overlap is None else overlap
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        unchanged, existing_n = self.store.is_unchanged(source, sha)
        if unchanged:
            return IngestStats(source=source, chunks=existing_n, skipped=True)
        chunks = chunk_text(text, size, ov)
        vectors = self.embedder.embed_passages(chunks)
        return self.store.upsert_document(
            source=source,
            file_type=file_type,
            content_sha256=sha,
            chunks=chunks,
            embeddings=vectors,
            model_name=self.embedder.model_name,
            dim=self.embedder.dim,
        )

    def ingest_file(self, path: Path | str, **kwargs) -> IngestStats:
        p = Path(path)
        text = extract_text(p)
        return self.ingest_text(text, _source_label(p), file_type="txt", **kwargs)

    def ingest_paths(
        self,
        paths: Iterable[Path | str],
        *,
        dry_run: bool = False,
        strict: bool = False,
        rebuild: bool = False,
    ) -> dict:
        txt_files: list[Path] = []
        ignored: list[str] = []
        for raw in paths:
            p = Path(raw)
            if p.is_file():
                if p.suffix.lower() != ".txt":
                    raise UnsupportedFileError(
                        f"Only .txt files are supported (got {p.suffix or 'no extension'}): {p}"
                    )
                txt_files.append(p)
            elif p.is_dir():
                for child in sorted(p.rglob("*")):
                    if not child.is_file():
                        continue
                    if child.suffix.lower() == ".txt":
                        txt_files.append(child)
                    else:
                        ignored.append(str(child))
            else:
                raise FileNotFoundError(p)

        txt_files = sorted(set(txt_files))
        if strict and ignored:
            raise UnsupportedFileError(
                f"Found {len(ignored)} non-.txt file(s) with --strict: {ignored[:5]}"
            )
        if rebuild and not dry_run:
            self.store.reset()

        results = []
        for p in txt_files:
            source = _source_label(p)
            text = extract_text(p)
            chunks = chunk_text(text, self.settings.chunk_size, self.settings.chunk_overlap)
            if dry_run:
                results.append(IngestStats(source=source, chunks=len(chunks)))
                continue
            sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            unchanged, existing_n = self.store.is_unchanged(source, sha)
            if unchanged:
                results.append(IngestStats(source=source, chunks=existing_n, skipped=True))
                continue
            vectors = self.embedder.embed_passages(chunks)
            results.append(self.store.upsert_document(
                source=source, file_type="txt", content_sha256=sha, chunks=chunks,
                embeddings=vectors, model_name=self.embedder.model_name, dim=self.embedder.dim,
            ))

        return {
            "files": results,
            "total_chunks": sum(r.chunks for r in results),
            "skipped": sum(1 for r in results if r.skipped),
            "updated": sum(1 for r in results if not r.skipped),
            "ignored": ignored,
            "dry_run": dry_run,
        }

    def retrieve(self, query: str, k: int | None = None) -> list[ChunkHit]:
        top = self.settings.rag_top_k if k is None else k
        meta, matrix = self.store.load_all()
        if not meta:
            return []
        qvec = self.embedder.embed_query(query)
        scores = cosine_similarity(matrix, qvec)
        idxs = top_k(scores, top, tie_breakers=[m["chunk_index"] for m in meta])
        return [
            ChunkHit(
                source=meta[i]["source"],
                chunk_index=meta[i]["chunk_index"],
                text=meta[i]["text"],
                score=float(scores[i]),
                doc_id=meta[i]["doc_id"],
                chunk_id=meta[i]["chunk_id"],
            )
            for i in idxs
        ]

    def corpus_summary(self) -> dict:
        sources = self.store.sources()
        return {
            "documents": len(sources),
            "chunks": self.store.stats()["chunks"],
            "sample_sources": [Path(s).name for s in sources[:6]],
        }
