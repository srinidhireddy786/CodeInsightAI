"""Code-aware chunking utilities using Python AST and language-aware splitters."""

from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path
from typing import Dict, List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

EXTENSION_TO_LANG: Dict[str, Language] = {
    ".py": Language.PYTHON,
    ".js": Language.JS,
    ".jsx": Language.JS,
    ".mjs": Language.JS,
    ".cjs": Language.JS,
    ".ts": Language.TS,
    ".tsx": Language.TS,
    ".java": Language.JAVA,
    ".go": Language.GO,
    ".rs": Language.RUST,
    ".c": Language.C,
    ".h": Language.C,
    ".cpp": Language.CPP,
    ".hpp": Language.CPP,
    ".cc": Language.CPP,
    ".cs": Language.CSHARP,
    ".rb": Language.RUBY,
    ".php": Language.PHP,
    ".html": Language.HTML,
    ".htm": Language.HTML,
    ".md": Language.MARKDOWN,
    ".markdown": Language.MARKDOWN,
}

# Heuristic regexes to annotate non-Python chunks with function/class symbols
SYMBOL_PATTERNS = [
    re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_]\w*)", re.MULTILINE),
    re.compile(r"^\s*(?:export\s+)?class\s+([A-Za-z_]\w*)", re.MULTILINE),
    re.compile(r"^\s*(?:public|private|protected)?\s*(?:static\s+)?[\w<>\[\]]+\s+([A-Za-z_]\w*)\s*\(", re.MULTILINE),
    re.compile(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", re.MULTILINE),
    re.compile(r"^\s*func\s+(?:\([^)]+\)\s*)?([A-Za-z_]\w*)\s*\(", re.MULTILINE),
    re.compile(r"^\s*fn\s+([A-Za-z_]\w*)\s*\(", re.MULTILINE),
]


def _make_chunk_id(prefix: str, file_path: str, index: int, content: str) -> str:
    digest = hashlib.sha1(f"{prefix}:{file_path}:{index}:{content[:120]}".encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{index}_{digest}"


def _extract_symbol_hint(text: str) -> tuple[Optional[str], Optional[str]]:
    class_match = re.search(r"^\s*(?:export\s+)?(?:public\s+)?class\s+([A-Za-z_]\w*)", text, re.MULTILINE)
    class_name = class_match.group(1) if class_match else None

    func_name: Optional[str] = None
    for pat in SYMBOL_PATTERNS:
        m = pat.search(text)
        if m and m.group(1) != class_name:
            func_name = m.group(1)
            break
    return func_name, class_name


def chunk_python_ast(
    source_code: str,
    base_metadata: Dict[str, str],
    chunk_size: int = 1200,
    chunk_overlap: int = 150,
) -> List[Document]:
    """Split Python source code along top-level AST classes/functions while preserving line numbers."""
    lines = source_code.splitlines()
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return []

    documents: List[Document] = []
    covered_ranges: List[tuple[int, int]] = []
    import_lines = [
        line for line in lines[:40]
        if line.strip().startswith(("import ", "from "))
    ]
    import_header = "\n".join(import_lines[:10])

    fallback_splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.PYTHON,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunk_counter = 0
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = getattr(node, "lineno", 1)
            end = getattr(node, "end_lineno", start)
            covered_ranges.append((start, end))
            segment = "\n".join(lines[start - 1 : end])

            class_name = node.name if isinstance(node, ast.ClassDef) else None
            func_name = node.name if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else None

            if len(segment) <= chunk_size:
                content = f"# File: {base_metadata.get('file_path', '')} (lines {start}-{end})\n{segment}"
                meta = {
                    **base_metadata,
                    "function_name": func_name,
                    "class_name": class_name,
                    "start_line": start,
                    "end_line": end,
                    "chunk_id": _make_chunk_id(base_metadata.get("repository_id", "code"), base_metadata.get("file_path", ""), chunk_counter, content),
                }
                documents.append(Document(page_content=content, metadata=meta))
                chunk_counter += 1
            else:
                # Split large classes/functions by methods if class, or language splitter
                sub_chunks = fallback_splitter.split_text(segment)
                for sub in sub_chunks:
                    sub_func, _ = _extract_symbol_hint(sub)
                    content = f"# File: {base_metadata.get('file_path', '')} ({class_name or func_name})\n{sub}"
                    meta = {
                        **base_metadata,
                        "function_name": sub_func or func_name,
                        "class_name": class_name,
                        "start_line": start,
                        "end_line": end,
                        "chunk_id": _make_chunk_id(base_metadata.get("repository_id", "code"), base_metadata.get("file_path", ""), chunk_counter, content),
                    }
                    documents.append(Document(page_content=content, metadata=meta))
                    chunk_counter += 1

    # Capture module-level code outside functions/classes (imports, constants, entrypoint)
    module_lines: List[str] = []
    for idx, line in enumerate(lines, start=1):
        if not any(s <= idx <= e for s, e in covered_ranges):
            module_lines.append(line)

    module_text = "\n".join(module_lines).strip()
    if module_text:
        for sub in fallback_splitter.split_text(module_text):
            header = f"# File: {base_metadata.get('file_path', '')} (module-level)\n"
            if import_header and import_header not in sub:
                content = f"{header}{sub}"
            else:
                content = f"{header}{sub}"
            meta = {
                **base_metadata,
                "function_name": None,
                "class_name": None,
                "start_line": 1,
                "end_line": len(lines),
                "chunk_id": _make_chunk_id(base_metadata.get("repository_id", "code"), base_metadata.get("file_path", ""), chunk_counter, content),
            }
            documents.append(Document(page_content=content, metadata=meta))
            chunk_counter += 1

    return documents


def chunk_source_file(
    content: str,
    file_path: str,
    base_metadata: Dict[str, object],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> List[Document]:
    """Chunk any supported source/documentation file using code-aware splitting."""
    ext = Path(file_path).suffix.lower()
    meta_str = {k: v for k, v in base_metadata.items()}
    meta_str["file_path"] = file_path
    meta_str["file_extension"] = ext or Path(file_path).name

    if ext == ".py":
        ast_docs = chunk_python_ast(
            content,
            base_metadata=meta_str,  # type: ignore[arg-type]
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if ast_docs:
            return ast_docs

    lang = EXTENSION_TO_LANG.get(ext)
    if lang is not None:
        splitter = RecursiveCharacterTextSplitter.from_language(
            language=lang,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    texts = splitter.split_text(content)
    docs: List[Document] = []
    prefix = str(base_metadata.get("repository_id") or base_metadata.get("document_id") or "doc")
    for idx, chunk_text in enumerate(texts):
        func_name, class_name = _extract_symbol_hint(chunk_text)
        # Approximate line numbers by locating snippet in original content
        pos = content.find(chunk_text[:80])
        start_line = content[:pos].count("\n") + 1 if pos >= 0 else None
        end_line = (start_line + chunk_text.count("\n")) if start_line is not None else None

        labeled_content = f"// File: {file_path}\n{chunk_text}" if ext not in {".md", ".txt", ".rst"} else chunk_text
        meta = {
            **meta_str,
            "function_name": func_name,
            "class_name": class_name,
            "start_line": start_line,
            "end_line": end_line,
            "chunk_index": idx,
            "chunk_id": _make_chunk_id(prefix, file_path, idx, chunk_text),
        }
        docs.append(Document(page_content=labeled_content, metadata=meta))

    return docs
