"""Pure-text recursive chunker: str -> list[str]."""

from __future__ import annotations

import re

SEPARATORS = [
    r"\n\n+",          # paragraphs
    r"\n",             # lines
    r"(?<=[.!?])\s+",  # sentences
    r"\s+",            # words
]


def _split_keep(text: str, sep_regex: str) -> list[str]:
    """Split on sep_regex, attaching the separator to the preceding piece."""
    pieces: list[str] = []
    last = 0
    for m in re.finditer(sep_regex, text):
        pieces.append(text[last:m.end()])
        last = m.end()
    if last < len(text):
        pieces.append(text[last:])
    return [p for p in pieces if p]


def _atomic_units(text: str, chunk_size: int, level: int = 0) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    if level >= len(SEPARATORS):
        return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    pieces = _split_keep(text, SEPARATORS[level])
    if len(pieces) <= 1:
        return _atomic_units(text, chunk_size, level + 1)
    out: list[str] = []
    for piece in pieces:
        out.extend(_atomic_units(piece, chunk_size, level + 1))
    return out


def _tail(text: str, overlap: int, max_lead: int) -> str:
    """Return at most overlap trailing characters, snapped forward to a word boundary."""
    budget = min(overlap, max_lead)
    if budget <= 0 or not text:
        return ""
    start = max(0, len(text) - budget)
    ws = text.find(" ", start)
    if ws != -1 and ws < len(text) and len(text) - (ws + 1) <= budget:
        start = ws + 1
    return text[start:]


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """Split plain text into overlapping chunks of at most chunk_size characters.

    Recursive boundaries: paragraphs -> lines -> sentences -> words -> hard slice.
    Overlap tails snap forward to the next word boundary so chunks never start mid-word.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    norm = text.replace("\r\n", "\n").replace("\r", "\n")
    norm = re.sub(r"\n{3,}", "\n\n", norm)
    if not norm.strip():
        return []

    units = _atomic_units(norm, chunk_size)
    chunks: list[str] = []
    current = ""
    for unit in units:
        if current and len(current) + len(unit) > chunk_size:
            chunks.append(current.strip())
            current = _tail(current, overlap, chunk_size - min(len(unit), chunk_size))
        if len(current) + len(unit) > chunk_size:
            if current.strip():
                chunks.append(current.strip())
            current = ""
        current += unit
    if current.strip():
        chunks.append(current.strip())
    return [c for c in chunks if c]
