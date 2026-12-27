"""Semantic retrieval, deduplication, reranking, and context budgeting."""

from __future__ import annotations

import hashlib
import re
from typing import Dict, List, Optional, Tuple

from langchain_core.documents import Document

from backend.app.config import get_settings
from backend.app.core.vector_store import VectorStoreManager
from backend.app.models.schemas import SourceReference
from backend.app.utils.security import sanitize_untrusted_text

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}")


def _tokenize_identifiers(text: str) -> set[str]:
    return {tok.lower() for tok in TOKEN_RE.findall(text or "") if len(tok) >= 2}


def _lexical_overlap_score(query_tokens: set[str], doc_text: str, metadata: dict) -> float:
    if not query_tokens:
        return 0.0
    meta_text = " ".join(
        str(metadata.get(k) or "")
        for k in ("file_path", "function_name", "class_name", "document_name", "section")
    )
    doc_tokens = _tokenize_identifiers(doc_text) | _tokenize_identifiers(meta_text)
    if not doc_tokens:
        return 0.0
    overlap = len(query_tokens & doc_tokens)
    return min(1.0, overlap / max(1, min(len(query_tokens), 8)))


def retrieve_relevant_chunks(
    vector_store: VectorStoreManager,
    query: str,
    top_k: Optional[int] = None,
    enable_reranking: Optional[bool] = None,
    max_context_chars: Optional[int] = None,
    metadata_filter: Optional[Dict[str, object]] = None,
    min_score_threshold: float = 0.15,
    untrusted_repo_mode: bool = False,
) -> Tuple[List[SourceReference], str, bool]:
    """Retrieve, deduplicate, optionally rerank, and format context for the LLM.

    Returns (source_references, formatted_context, context_sufficient).
    """
    settings = get_settings()
    k = top_k or settings.top_k_retrieval
    rerank = settings.enable_reranking if enable_reranking is None else enable_reranking
    char_budget = max_context_chars or settings.max_context_chars

    fetch_k = k * 2 if rerank else k
    raw_results = vector_store.similarity_search_with_scores(
        query=query,
        k=fetch_k,
        metadata_filter=metadata_filter,
    )

    if not raw_results:
        return [], "", False

    query_tokens = _tokenize_identifiers(query)

    scored_items: List[Tuple[Document, float, float]] = []
    seen_hashes: set[str] = set()

    for doc, sim_score in raw_results:
        normalized_content = " ".join(doc.page_content.split())
        content_hash = hashlib.sha1(normalized_content.encode("utf-8")).hexdigest()
        if content_hash in seen_hashes:
            continue
        seen_hashes.add(content_hash)

        if rerank:
            lex_score = _lexical_overlap_score(query_tokens, doc.page_content, doc.metadata)
            combined_score = round(0.75 * sim_score + 0.25 * lex_score, 4)
        else:
            combined_score = sim_score

        scored_items.append((doc, sim_score, combined_score))

    if rerank:
        scored_items.sort(key=lambda item: item[2], reverse=True)

    selected = scored_items[:k]
    if not selected:
        return [], "", False

    best_sim = max(item[1] for item in selected)
    context_sufficient = best_sim >= min_score_threshold

    sources: List[SourceReference] = []
    context_blocks: List[str] = []
    used_chars = 0

    for idx, (doc, sim_score, rerank_score) in enumerate(selected, start=1):
        meta = doc.metadata or {}
        raw_text = doc.page_content
        safe_text = sanitize_untrusted_text(raw_text) if untrusted_repo_mode else raw_text

        snippet = safe_text[:320].strip()
        if len(safe_text) > 320:
            snippet += "..."

        file_path = meta.get("file_path")
        doc_name = str(meta.get("document_name") or file_path or meta.get("source") or f"Source {idx}")
        source_label = str(meta.get("source") or file_path or doc_name)

        ref = SourceReference(
            chunk_id=str(meta.get("chunk_id") or f"chunk_{idx}"),
            source=source_label,
            document_name=doc_name,
            section=meta.get("section"),
            score=round(sim_score, 4),
            rerank_score=round(rerank_score, 4) if rerank else None,
            snippet=snippet,
            file_path=file_path,
            function_name=meta.get("function_name"),
            class_name=meta.get("class_name"),
            start_line=meta.get("start_line"),
            end_line=meta.get("end_line"),
            branch=meta.get("branch"),
            commit_sha=meta.get("commit_sha"),
        )
        sources.append(ref)

        location_bits = []
        if file_path:
            location_bits.append(f"file={file_path}")
        if meta.get("class_name"):
            location_bits.append(f"class={meta['class_name']}")
        if meta.get("function_name"):
            location_bits.append(f"function={meta['function_name']}")
        if meta.get("start_line") and meta.get("end_line"):
            location_bits.append(f"lines={meta['start_line']}-{meta['end_line']}")
        if meta.get("section"):
            location_bits.append(f"section={meta['section']}")

        header = f"[Source {idx}] {doc_name}" + (f" ({', '.join(location_bits)})" if location_bits else "")
        if untrusted_repo_mode:
            block = f"{header}\n<untrusted_repo_code>\n{safe_text}\n</untrusted_repo_code>"
        else:
            block = f"{header}\n{safe_text}"

        if used_chars + len(block) > char_budget and context_blocks:
            remaining = char_budget - used_chars
            if remaining > 250:
                context_blocks.append(block[:remaining] + "\n...[truncated for context limit]")
            break

        context_blocks.append(block)
        used_chars += len(block) + 2

    return sources, "\n\n".join(context_blocks), context_sufficient
