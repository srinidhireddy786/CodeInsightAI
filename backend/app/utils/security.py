"""Security utilities for GitHub repository handling, path safety, and prompt sanitization."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, Tuple
from urllib.parse import urlparse

# Directories that must always be excluded when indexing repositories
IGNORED_DIRECTORIES = {
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "venv",
    ".venv",
    "env",
    ".env",
    "virtualenv",
    "build",
    "dist",
    "out",
    "target",
    ".next",
    ".nuxt",
    ".svelte-kit",
    "coverage",
    ".tox",
    "vendor",
    "bower_components",
    ".idea",
    ".vscode",
    "eggs",
    "*.egg-info",
}

# Sensitive or non-source files that must never be indexed or exposed
SENSITIVE_FILENAMES = {
    ".env",
    ".env.local",
    ".env.production",
    ".env.development",
    ".env.staging",
    ".npmrc",
    ".pypirc",
    ".netrc",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "credentials.json",
    "secrets.json",
    "service-account.json",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "Cargo.lock",
    "composer.lock",
}

SENSITIVE_EXTENSIONS = {
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".crt",
    ".cer",
    ".der",
    ".jks",
    ".keystore",
    ".secret",
}

BINARY_AND_MEDIA_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".ico", ".svg", ".tiff",
    ".mp3", ".mp4", ".wav", ".avi", ".mov", ".mkv", ".webm", ".ogg", ".flac",
    ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".rar",
    ".exe", ".dll", ".so", ".dylib", ".bin", ".o", ".a", ".class", ".jar", ".pyc", ".pyo",
    ".woff", ".woff2", ".ttf", ".otf", ".eot",
    ".db", ".sqlite", ".sqlite3", ".parquet", ".pkl", ".pickle", ".pt", ".pth", ".safetensors",
    ".onnx", ".faiss", ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
}

SUPPORTED_CODE_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
    ".java", ".kt", ".scala", ".go", ".rs",
    ".c", ".h", ".cpp", ".hpp", ".cc", ".cxx", ".cs",
    ".rb", ".php", ".swift", ".r", ".dart", ".lua", ".sh", ".bash", ".zsh",
    ".html", ".htm", ".css", ".scss", ".sass", ".less",
    ".sql", ".graphql", ".gql",
    ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".xml",
    ".md", ".markdown", ".rst", ".txt",
}

SPECIAL_FILENAMES = {
    "readme", "readme.md", "readme.txt", "readme.rst",
    "dockerfile", "makefile", "procfile", "license",
    "requirements.txt", "pyproject.toml", "setup.py", "setup.cfg",
    "package.json", "tsconfig.json", "cargo.toml", "go.mod", "pom.xml",
    ".gitignore", ".dockerignore",
}

GITHUB_OWNER_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
PROMPT_INJECTION_PATTERNS = [
    re.compile(r"(?i)ignore\s+(all\s+)?(previous|prior|above)\s+instructions"),
    re.compile(r"(?i)system\s+prompt"),
    re.compile(r"(?i)reveal\s+(your\s+)?(secrets|api\s*key|token|password)"),
    re.compile(r"(?i)you\s+are\s+now\s+in\s+developer\s+mode"),
]


def parse_github_url(raw_url: str) -> Tuple[str, str, Optional[str]]:
    """Validate and extract (owner, repo, optional_branch) from a GitHub URL.

    Raises ValueError if the URL is not a valid GitHub repository URL.
    """
    if not raw_url or not isinstance(raw_url, str):
        raise ValueError("GitHub repository URL is required.")

    cleaned = raw_url.strip()
    if not cleaned.startswith(("https://", "http://")):
        raise ValueError("GitHub URL must start with https://github.com/.")

    parsed = urlparse(cleaned)
    if parsed.scheme not in {"https", "http"}:
        raise ValueError("Unsupported URL scheme.")

    host = (parsed.hostname or "").lower()
    if host not in {"github.com", "www.github.com"}:
        raise ValueError("Only github.com repository URLs are supported.")

    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        raise ValueError("GitHub URL must include owner and repository name (https://github.com/owner/repo).")

    owner = parts[0]
    repo = parts[1]
    if repo.endswith(".git"):
        repo = repo[:-4]

    if not GITHUB_OWNER_REPO_RE.match(owner) or not GITHUB_OWNER_REPO_RE.match(repo):
        raise ValueError("Invalid GitHub owner or repository name.")
    if owner in {".", ".."} or repo in {".", ".."}:
        raise ValueError("Invalid GitHub owner or repository name.")

    branch: Optional[str] = None
    if len(parts) >= 4 and parts[2] == "tree":
        branch = "/".join(parts[3:])

    return owner, repo, branch


def safe_resolve_path(base_dir: Path, relative_path: str) -> Path:
    """Resolve relative_path safely inside base_dir, preventing path traversal."""
    if not relative_path or relative_path.startswith("/") or "\x00" in relative_path:
        raise ValueError(f"Unsafe path rejected: {relative_path!r}")

    base_resolved = base_dir.resolve()
    candidate = (base_resolved / relative_path).resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"Path traversal attempt rejected: {relative_path!r}") from exc
    return candidate


def is_ignored_repo_path(rel_path: str) -> bool:
    """Return True if a repository file path should be skipped for security or noise."""
    normalized = rel_path.replace("\\", "/").lstrip("/")
    if not normalized:
        return True

    parts = normalized.split("/")
    for part in parts[:-1]:
        lowered = part.lower()
        if lowered in IGNORED_DIRECTORIES or lowered.endswith(".egg-info"):
            return True

    filename = parts[-1]
    lower_name = filename.lower()

    if lower_name in SENSITIVE_FILENAMES or lower_name.startswith(".env."):
        return True

    ext = Path(lower_name).suffix
    if ext in SENSITIVE_EXTENSIONS or ext in BINARY_AND_MEDIA_EXTENSIONS:
        return True

    if lower_name.endswith(".min.js") or lower_name.endswith(".min.css") or lower_name.endswith(".map"):
        return True

    if lower_name in SPECIAL_FILENAMES:
        return False

    if ext in SUPPORTED_CODE_EXTENSIONS:
        return False

    # Skip unknown extensions to avoid accidentally indexing binary blobs
    return True


def sanitize_untrusted_text(text: str) -> str:
    """Neutralize obvious prompt-injection directives inside untrusted repository data."""
    if not text:
        return ""
    sanitized = text
    for pattern in PROMPT_INJECTION_PATTERNS:
        sanitized = pattern.sub("[redacted-untrusted-directive]", sanitized)
    return sanitized


def redact_secret(message: str, token: Optional[str]) -> str:
    """Ensure secret tokens never appear in logs or user-facing error messages."""
    if not message:
        return message
    result = message
    if token:
        result = result.replace(token, "***REDACTED***")
    # Also redact common GitHub/HF token patterns
    result = re.sub(r"gh[pousr]_[A-Za-z0-9_]{10,}", "***REDACTED_GH_TOKEN***", result)
    result = re.sub(r"hf_[A-Za-z0-9]{10,}", "***REDACTED_HF_TOKEN***", result)
    return result
