"""Validation helpers for documents, queries, and API inputs."""

from __future__ import annotations

from pathlib import Path

ALLOWED_KNOWLEDGE_EXTENSIONS = {
    ".pdf", ".txt", ".md", ".markdown", ".rst",
    ".py", ".js", ".jsx", ".ts", ".tsx",
    ".java", ".c", ".h", ".cpp", ".hpp", ".go", ".rs",
    ".html", ".css", ".sql", ".json", ".yaml", ".yml",
}

MAX_KNOWLEDGE_FILE_BYTES = 10 * 1024 * 1024  # 10 MB


def validate_knowledge_filename(filename: str) -> str:
    """Validate uploaded knowledge-base filename and extension."""
    if not filename or not filename.strip():
        raise ValueError("Uploaded filename cannot be empty.")

    safe_name = Path(filename).name.strip()
    if not safe_name or safe_name in {".", ".."}:
        raise ValueError("Invalid filename.")

    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_KNOWLEDGE_EXTENSIONS:
        supported = ", ".join(sorted(ALLOWED_KNOWLEDGE_EXTENSIONS))
        raise ValueError(f"Unsupported file format '{ext}'. Supported formats: {supported}")

    return safe_name


def validate_query_text(query: str) -> str:
    """Ensure user query is non-empty after stripping whitespace."""
    cleaned = (query or "").strip()
    if not cleaned:
        raise ValueError("Query cannot be empty. Please enter a programming question or instruction.")
    return cleaned
