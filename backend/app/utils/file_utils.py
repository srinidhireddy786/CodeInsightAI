"""File I/O, text extraction, cleaning, and metadata persistence helpers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, List, Tuple

from pypdf import PdfReader


def clean_extracted_text(text: str) -> str:
    """Normalize line endings, strip control characters, and collapse excessive blank lines."""
    if not text:
        return ""
    # Remove null bytes and non-printable control chars except \n and \t
    cleaned = text.replace("\x00", "")
    cleaned = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse 4+ consecutive blank lines down to 2
    cleaned = re.sub(r"\n{4,}", "\n\n\n", cleaned)
    # Strip trailing whitespace on lines
    cleaned = "\n".join(line.rstrip() for line in cleaned.split("\n"))
    return cleaned.strip()


def extract_text_from_file(file_path: Path) -> List[Tuple[str, str]]:
    """Extract (section_label, text) pairs from a supported file.

    Returns a list of sections (per-page for PDFs, single full section for text/code files).
    Raises ValueError on corrupted or unreadable documents.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = file_path.suffix.lower()

    if ext == ".pdf":
        try:
            reader = PdfReader(str(file_path))
            sections: List[Tuple[str, str]] = []
            for idx, page in enumerate(reader.pages, start=1):
                raw_text = page.extract_text() or ""
                cleaned = clean_extracted_text(raw_text)
                if cleaned:
                    sections.append((f"Page {idx}", cleaned))
            if not sections:
                raise ValueError("PDF contains no extractable text (it may be scanned or empty).")
            return sections
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Failed to read PDF file '{file_path.name}': {exc}") from exc

    # Text / Markdown / Code files
    raw_bytes = file_path.read_bytes()
    if b"\x00" in raw_bytes[:4096]:
        raise ValueError(f"File '{file_path.name}' appears to be binary and cannot be indexed as text.")

    text: str
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = raw_bytes.decode("latin-1")
        except Exception as exc:
            raise ValueError(f"Could not decode text file '{file_path.name}': {exc}") from exc

    cleaned = clean_extracted_text(text)
    if not cleaned:
        raise ValueError(f"File '{file_path.name}' is empty after text cleaning.")

    return [("Full Document", cleaned)]


def read_json_file(path: Path, default: Any) -> Any:
    """Safely read JSON from disk, returning default if file does not exist."""
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def write_json_file(path: Path, data: Any) -> None:
    """Atomically write JSON data to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)
