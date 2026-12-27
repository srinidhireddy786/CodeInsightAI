"""Unit and integration tests for RAG preprocessing, FAISS persistence, prompts, and pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from backend.app.core.prompt_templates import build_task_prompt
from backend.app.core.rag_pipeline import RAGPipeline
from backend.app.core.retrieval import retrieve_relevant_chunks
from backend.app.core.vector_store import VectorStoreManager
from backend.app.models.schemas import TaskType
from backend.app.utils.file_utils import clean_extracted_text, extract_text_from_file


class DeterministicHashEmbeddings(Embeddings):
    """Lightweight deterministic character-trigram embeddings for isolated unit tests."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float32)
        lower = f" {text.lower()} "
        for i in range(max(1, len(lower) - 2)):
            tri = lower[i : i + 3]
            idx = hash(tri) % self.dim
            vec[idx] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeEmbeddingManager:
    def __init__(self) -> None:
        self._emb = DeterministicHashEmbeddings()

    def get_embeddings(self) -> Embeddings:
        return self._emb


class StubModelManager:
    model_id = "stub/test-model"

    class _Prov:
        value = "local_hf"

    provider = _Prov()

    def __init__(self) -> None:
        self.last_prompt = ""

    def as_langchain_runnable(self):
        from langchain_core.runnables import RunnableLambda

        def _run(prompt):
            self.last_prompt = str(prompt)
            return "Grounded response citing [Source 1]."

        return RunnableLambda(_run)


def test_clean_extracted_text():
    raw = "line1\x00\r\nline2   \r\n\n\n\n\nline3\x07"
    cleaned = clean_extracted_text(raw)
    assert "\x00" not in cleaned
    assert "\r" not in cleaned
    assert "\x07" not in cleaned
    assert "\n\n\n\n" not in cleaned
    assert cleaned == "line1\nline2\n\n\nline3"


def test_extract_text_rejects_binary(tmp_path: Path):
    bin_file = tmp_path / "binary.txt"
    bin_file.write_bytes(b"\x00\x01\x02\x03binarydata")
    with pytest.raises(ValueError, match="binary"):
        extract_text_from_file(bin_file)


def test_vector_store_save_load_and_dedup_retrieval(tmp_path: Path):
    index_dir = tmp_path / "faiss_idx"
    emb_mgr = FakeEmbeddingManager()
    store = VectorStoreManager(index_dir, embedding_manager=emb_mgr)  # type: ignore[arg-type]

    docs = [
        Document(
            page_content="FastAPI uses Pydantic models for request validation and Swagger OpenAPI docs.",
            metadata={"chunk_id": "c1", "document_name": "fastapi.md", "source": "fastapi.md"},
        ),
        Document(
            page_content="FastAPI uses Pydantic models for request validation and Swagger OpenAPI docs.",
            metadata={"chunk_id": "c1_dup", "document_name": "fastapi.md", "source": "fastapi.md"},
        ),
        Document(
            page_content="FAISS performs fast dense vector similarity search for RAG pipelines.",
            metadata={"chunk_id": "c2", "document_name": "faiss.md", "source": "faiss.md"},
        ),
    ]
    count = store.build_from_documents(docs)
    assert count == 3
    assert store.exists_on_disk()

    # Reload from disk into a fresh manager
    reloaded = VectorStoreManager(index_dir, embedding_manager=emb_mgr)  # type: ignore[arg-type]
    sources, context, sufficient = retrieve_relevant_chunks(
        reloaded,
        query="How does FastAPI validate requests?",
        top_k=3,
        min_score_threshold=0.05,
    )
    assert len(sources) == 2  # duplicate chunk removed
    assert sufficient is True
    assert "fastapi.md" in context


def test_task_prompt_templates_include_grounding_and_untrusted_tags():
    for task in (
        TaskType.QUERY,
        TaskType.GENERATE,
        TaskType.EXPLAIN,
        TaskType.DEBUG,
        TaskType.OPTIMIZE,
        TaskType.DOCUMENT,
    ):
        prompt = build_task_prompt(
            task_type=task,
            query="Test query",
            context="[Source 1] sample",
            language="python",
            code="def f(): return 1",
        )
        assert "Never invent APIs" in prompt
        assert "[Source 1] sample" in prompt

    repo_prompt = build_task_prompt(
        task_type=TaskType.REPOSITORY,
        query="Explain architecture",
        context="<untrusted_repo_code>def main(): pass</untrusted_repo_code>",
        repo_name="owner/repo",
        branch="main",
    )
    assert "<untrusted_repo_code>" in repo_prompt
    assert "owner/repo" in repo_prompt


def test_rag_pipeline_rag_vs_no_rag(tmp_path: Path):
    index_dir = tmp_path / "kb_idx"
    emb_mgr = FakeEmbeddingManager()
    store = VectorStoreManager(index_dir, embedding_manager=emb_mgr)  # type: ignore[arg-type]
    store.build_from_documents([
        Document(
            page_content="Binary search runs in O(log n) time on sorted arrays.",
            metadata={"chunk_id": "bs1", "document_name": "algorithms.md", "source": "algorithms.md"},
        )
    ])

    stub_llm = StubModelManager()
    pipeline = RAGPipeline(kb_vector_store=store, model_manager=stub_llm)  # type: ignore[arg-type]

    with_rag = pipeline.run(query="What is binary search time complexity?", use_rag=True)
    assert with_rag["used_rag"] is True
    assert len(with_rag["sources"]) == 1
    assert "O(log n)" in stub_llm.last_prompt

    without_rag = pipeline.run(query="What is binary search time complexity?", use_rag=False)
    assert without_rag["used_rag"] is False
    assert without_rag["sources"] == []
    assert "RAG disabled" in stub_llm.last_prompt
