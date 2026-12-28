"""M3: text-only loader, chunker, SQLite store, NumPy retrieval, and CLI gates."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from rag.chunking import chunk_text
from rag.cli import build_parser, main
from rag.config import ROOT, Settings
from rag.embeddings import _l2_normalize
from rag.loaders import UnsupportedFileError, extract_text
from rag.rag import RAGIndex
from rag.retrieval import cosine_similarity, top_k
from rag.store import VectorStore


class FakeEmbedder:
    """Offline deterministic word-hash embedder (no ONNX, no downloads)."""

    model_name = "fake-hash-32"
    dim = 32

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in text.lower().split():
            h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16)
            v[h % self.dim] += 1.0
        return _l2_normalize(v)[0]

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec(text)


@pytest.fixture
def fake_index(tmp_settings):
    return RAGIndex(tmp_settings, store=VectorStore(tmp_settings.path(tmp_settings.rag_db_path)),
                    embedder=FakeEmbedder())


# --- Loader -----------------------------------------------------------------

def test_loader_only_accepts_txt(tmp_path):
    p = tmp_path / "note.txt"
    p.write_bytes(b"\xef\xbb\xbfLine one\r\nLine two\r")
    assert extract_text(p) == "Line one\nLine two\n"

    for bad in ("doc.pdf", "doc.md", "doc.json", "noext"):
        q = tmp_path / bad
        q.write_text("hello", encoding="utf-8")
        with pytest.raises(UnsupportedFileError, match="Only .txt"):
            extract_text(q)
    with pytest.raises(FileNotFoundError):
        extract_text(tmp_path / "missing.txt")


# --- Chunker ----------------------------------------------------------------

def test_chunk_text_pure_text_signature():
    assert chunk_text("   \n\n  ") == []
    assert chunk_text("short note") == ["short note"]
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=10, overlap=10)


def test_chunk_text_respects_boundary_and_overlap():
    text = "\n\n".join(f"Paragraph {i}. " + ("word " * 60) for i in range(1, 9))
    chunks = chunk_text(text, chunk_size=300, overlap=60)
    assert len(chunks) >= 8
    assert all(0 < len(c) <= 300 for c in chunks)
    assert all(c == c.strip() for c in chunks)
    # Adjacent chunks share overlapping tail/head content
    assert chunks[0][-40:].strip().split()[-2:] == chunks[1].split()[:2]


def test_chunk_text_hard_slices_unbroken_string():
    text = "x" * 950
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    assert len(chunks) == 4
    assert all(len(c) <= 300 for c in chunks)


def test_chunk_text_deterministic():
    text = ("Northstar XR-4 recall bulletin EB-07.\n\n" * 40)
    assert chunk_text(text, 400, 80) == chunk_text(text, 400, 80)


# --- Embeddings / retrieval -------------------------------------------------

def test_l2_normalize_handles_zero_vectors():
    out = _l2_normalize([[3.0, 4.0], [0.0, 0.0]])
    np.testing.assert_allclose(out[0], [0.6, 0.8], atol=1e-6)
    np.testing.assert_allclose(out[1], [0.0, 0.0])


def test_cosine_and_top_k_deterministic_ties():
    m = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    q = np.array([1.0, 0.0], dtype=np.float32)
    scores = cosine_similarity(m, q)
    np.testing.assert_allclose(scores, [1.0, 0.0, 1.0], atol=1e-6)
    assert top_k(scores, 3) == [0, 2, 1]
    assert top_k(scores, 1) == [0]
    assert top_k(np.array([], dtype=np.float32), 4) == []


# --- Store / RAGIndex -------------------------------------------------------

def test_ingest_text_incremental_and_rebuild(fake_index):
    a = "OVERHEAT thermal pad recall EB-07 batch B2025-14 XR-4"
    b = "Industrial arm WP-IND-2024 calibration MOTOR_ERR"

    s1 = fake_index.ingest_text(a, "note-a")
    assert s1.chunks == 1 and not s1.skipped
    s2 = fake_index.ingest_text(a, "note-a")
    assert s2.skipped and s2.chunks == 1

    s3 = fake_index.ingest_text(b, "note-b")
    assert not s3.skipped
    s4 = fake_index.ingest_text(a + " updated", "note-a")
    assert not s4.skipped and s4.old_chunks == 1

    hits = fake_index.retrieve("OVERHEAT thermal pad", k=2)
    assert len(hits) == 2
    assert hits[0].source == "note-a"
    assert 0.0 <= hits[0].score <= 1.0 + 1e-6

    fake_index.store.reset()
    assert fake_index.retrieve("OVERHEAT") == []


def test_store_rejects_model_mismatch(fake_index):
    with pytest.raises(RuntimeError, match="cannot use"):
        fake_index.store.check_model("other-model", 16)
    fake_index.store.check_model("fake-hash-32", 32)


def test_ingest_paths_skips_non_txt_and_supports_strict(tmp_path, fake_index):
    d = tmp_path / "docs"
    d.mkdir()
    (d / "a.txt").write_text("OVERHEAT recall EB-07", encoding="utf-8")
    (d / "b.pdf").write_text("ignored", encoding="utf-8")
    (d / "nested").mkdir()
    (d / "nested" / "c.txt").write_text("WP-IND-2024", encoding="utf-8")

    report = fake_index.ingest_paths([d])
    assert report["total_chunks"] == 2
    assert report["updated"] == 2
    assert len(report["ignored"]) == 1 and report["ignored"][0].endswith("b.pdf")
    assert fake_index.ingest_paths([d])["skipped"] == 2
    assert len(fake_index.retrieve("EB-07")) == 2

    with pytest.raises(UnsupportedFileError, match="--strict"):
        fake_index.ingest_paths([d], strict=True)
    with pytest.raises(UnsupportedFileError):
        fake_index.ingest_paths([d / "b.pdf"])


def test_dry_run_does_not_write_index(tmp_path, fake_index):
    p = tmp_path / "note.txt"
    p.write_text("overheat note", encoding="utf-8")
    report = fake_index.ingest_paths([p], dry_run=True)
    assert report["total_chunks"] == 1
    assert fake_index.store.stats()["chunks"] == 0


def test_ingest_cli_dry_run_and_strict(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RAG_DB_PATH", str(tmp_path / "cli_rag.db"))
    assert main(["ingest", "--dry-run", str(ROOT / "data" / "sample_docs")]) == 0
    out = capsys.readouterr().out
    assert "16 .txt files" in out
    assert "Skipped 1 non-.txt" in out
    with pytest.raises(UnsupportedFileError):
        main(["ingest", "--dry-run", "--strict", str(ROOT / "data" / "sample_docs")])


def test_ingest_text_and_search_cli_offline(tmp_settings, monkeypatch, capsys):
    import rag.rag as rag_mod

    idx = RAGIndex(tmp_settings, store=VectorStore(tmp_settings.path(tmp_settings.rag_db_path)),
                   embedder=FakeEmbedder())
    monkeypatch.setattr(rag_mod, "RAGIndex", lambda _settings: idx)

    assert main(["ingest-text", "--source", "cli-note", "--text", "OVERHEAT EB-07 B2025-14"]) == 0
    assert "cli-note" in capsys.readouterr().out

    assert main(["search", "OVERHEAT EB-07", "--k", "1"]) == 0
    out = capsys.readouterr().out
    assert "[1] cli-note (chunk #0) score=" in out

    assert main(["search", "OVERHEAT", "--k", "1", "--json"]) == 0
    import json
    data = json.loads(capsys.readouterr().out)
    assert len(data) == 1 and data[0]["source"] == "cli-note"


def test_sample_corpus_has_shared_codes():
    docs = ROOT / "data" / "sample_docs"
    txts = sorted(docs.glob("*.txt"))
    assert len(txts) == 16
    blob = "\n".join(p.read_text(encoding="utf-8") for p in txts)
    for code in ("WP-HOME-2025", "WP-IND-2024", "EB-07", "B2025-14", "OVERHEAT",
                 "26 months", "14 → 20 months", "7.4 N·m"):
        assert code in blob, f"missing canary/code {code}"
