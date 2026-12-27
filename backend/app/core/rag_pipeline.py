"""End-to-end LangChain RAG pipeline orchestrator."""

from __future__ import annotations

import time
from typing import Dict, List, Optional

from langchain_core.runnables import RunnableLambda

from backend.app.config import KB_STORAGE_DIR, get_settings
from backend.app.core.model_manager import ModelManager, get_model_manager
from backend.app.core.prompt_templates import build_task_prompt
from backend.app.core.retrieval import retrieve_relevant_chunks
from backend.app.core.vector_store import VectorStoreManager
from backend.app.models.schemas import SourceReference, TaskType


class RAGPipeline:
    """Coordinates semantic retrieval, prompt construction, and Transformer generation."""

    def __init__(
        self,
        kb_vector_store: Optional[VectorStoreManager] = None,
        model_manager: Optional[ModelManager] = None,
    ) -> None:
        self.kb_vector_store = kb_vector_store or VectorStoreManager(KB_STORAGE_DIR)
        self.model_manager = model_manager or get_model_manager()

    def run(
        self,
        query: str,
        task_type: TaskType = TaskType.QUERY,
        language: str = "python",
        code: Optional[str] = None,
        error_message: Optional[str] = None,
        use_rag: bool = True,
        top_k: Optional[int] = None,
        vector_store: Optional[VectorStoreManager] = None,
        metadata_filter: Optional[Dict[str, object]] = None,
        repo_name: str = "",
        branch: str = "",
        repo_overview: str = "",
        untrusted_repo_mode: bool = False,
    ) -> dict:
        settings = get_settings()
        total_start = time.perf_counter()

        target_store = vector_store or self.kb_vector_store
        sources: List[SourceReference] = []
        context = ""
        context_sufficient = False
        retrieval_ms = 0.0

        if use_rag:
            ret_start = time.perf_counter()
            if target_store.exists_on_disk():
                sources, context, context_sufficient = retrieve_relevant_chunks(
                    vector_store=target_store,
                    query=query,
                    top_k=top_k or settings.top_k_retrieval,
                    metadata_filter=metadata_filter,
                    untrusted_repo_mode=untrusted_repo_mode,
                )
            retrieval_ms = round((time.perf_counter() - ret_start) * 1000, 2)

        # Build prompt via LangChain Runnable chain
        prompt_builder = RunnableLambda(
            lambda _: build_task_prompt(
                task_type=task_type,
                query=query,
                context=context if use_rag else "RAG disabled by user; answer from general programming knowledge only.",
                language=language,
                code=code or "",
                error_message=error_message or "",
                repo_name=repo_name,
                branch=branch,
                repo_overview=repo_overview,
            )
        )
        llm_chain = prompt_builder | self.model_manager.as_langchain_runnable()

        gen_start = time.perf_counter()
        answer = llm_chain.invoke({})
        generation_ms = round((time.perf_counter() - gen_start) * 1000, 2)
        total_ms = round((time.perf_counter() - total_start) * 1000, 2)

        if use_rag and not context_sufficient and task_type in {TaskType.QUERY, TaskType.REPOSITORY}:
            notice = (
                "\n\n> **Retrieval Notice:** No high-confidence matching passages were found in the "
                "indexed knowledge base or repository for this query. Verify against primary sources or "
                "index relevant documentation/files."
            )
            if "insufficient" not in answer.lower() and "no relevant" not in answer.lower():
                answer = f"{answer.rstrip()}{notice}"

        return {
            "answer": answer,
            "sources": sources,
            "used_rag": use_rag,
            "context_sufficient": context_sufficient,
            "model_used": self.model_manager.model_id,
            "provider": self.model_manager.provider.value,
            "retrieval_latency_ms": retrieval_ms,
            "generation_latency_ms": generation_ms,
            "total_latency_ms": total_ms,
        }


_rag_pipeline: Optional[RAGPipeline] = None


def get_rag_pipeline() -> RAGPipeline:
    global _rag_pipeline
    if _rag_pipeline is None:
        _rag_pipeline = RAGPipeline()
    return _rag_pipeline
