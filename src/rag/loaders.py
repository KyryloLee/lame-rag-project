"""Text-only file loader. Supported input: .txt files, returned as plain str."""

from __future__ import annotations

from pathlib import Path


class UnsupportedFileError(ValueError):
    """Raised when a file is not a supported .txt file."""


def extract_text(path: Path | str) -> str:
    """Read a UTF-8 .txt file and return plain text (no metadata, no page numbers)."""
    p = Path(path)
    if p.suffix.lower() != ".txt":
        raise UnsupportedFileError(
            f"Only .txt files are supported (got {p.suffix or 'no extension'}): {p}"
        )
    if not p.is_file():
        raise FileNotFoundError(p)
    text = p.read_text(encoding="utf-8-sig", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")
