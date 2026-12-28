"""From-scratch NumPy cosine similarity and deterministic top-k selection."""

from __future__ import annotations

import numpy as np


def cosine_similarity(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray:
    """Cosine similarity of each row in matrix against vector; 0 for zero vectors."""
    m = np.asarray(matrix, dtype=np.float32)
    v = np.asarray(vector, dtype=np.float32).ravel()
    if m.ndim == 1:
        m = m[None, :]
    if m.size == 0:
        return np.zeros((0,), dtype=np.float32)
    m_norms = np.linalg.norm(m, axis=1)
    v_norm = float(np.linalg.norm(v))
    denom = np.maximum(m_norms * v_norm, 1e-12)
    return (m @ v / denom).astype(np.float32)


def top_k(scores: np.ndarray, k: int, tie_breakers: list[int] | None = None) -> list[int]:
    """Return up to k indices ordered by descending score, then ascending tie-breaker."""
    s = np.asarray(scores, dtype=np.float32)
    n = len(s)
    if n == 0 or k <= 0:
        return []
    count = min(k, n)
    if count < n:
        candidates = np.argpartition(-s, kth=count - 1)[:count]
    else:
        candidates = np.arange(n)
    tb = tie_breakers if tie_breakers is not None else list(range(n))
    return sorted((int(i) for i in candidates), key=lambda i: (-float(s[i]), tb[i]))
