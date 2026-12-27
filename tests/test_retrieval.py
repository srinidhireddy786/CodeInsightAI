"""Retrieval evaluation tests measuring Recall@k and Mean Reciprocal Rank (MRR)."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.documents import Document

from backend.app.core.embeddings import get_embedding_manager
from backend.app.core.retrieval import retrieve_relevant_chunks
from backend.app.core.vector_store import VectorStoreManager

CORPUS = [
    ("doc_fastapi", "FastAPI defines REST endpoints using @app.get and validates JSON bodies with Pydantic BaseModel classes."),
    ("doc_faiss", "FAISS IndexFlatIP computes inner product similarity over normalized dense sentence-transformer embeddings."),
    ("doc_binary_search", "Iterative binary search maintains low and high pointers and halves the sorted search interval in O(log n) time."),
    ("doc_bfs", "Breadth-first search (BFS) uses a FIFO queue (collections.deque) to traverse graph layers and find shortest unweighted paths."),
    ("doc_docker", "A multi-stage Dockerfile reduces container image size by copying compiled artifacts from a builder stage."),
    ("doc_git_rebasing", "git rebase replays feature branch commits onto an updated base branch, keeping commit history linear."),
    ("doc_sql_index", "A B-tree database index speeds up WHERE equality and range queries at the cost of extra write overhead."),
    ("doc_async_py", "Python asyncio uses an event loop with async def coroutines and await expressions for non-blocking I/O."),
]

BENCHMARK_QUERIES = [
    ("How does FastAPI validate request payloads?", "doc_fastapi"),
    ("Which algorithm finds shortest paths in an unweighted graph using a queue?", "doc_bfs"),
    ("What is the time complexity and pointer logic of iterative binary search?", "doc_binary_search"),
    ("How does FAISS compare normalized vector embeddings?", "doc_faiss"),
    ("How can I keep Docker container images small using multi-stage builds?", "doc_docker"),
    ("How do B-tree indexes affect SQL queries and writes?", "doc_sql_index"),
    ("How does Python handle concurrent non-blocking I/O with coroutines?", "doc_async_py"),
]


def _compute_recall_and_mrr(store: VectorStoreManager, k: int = 3) -> tuple[float, float]:
    hits = 0
    rr_sum = 0.0
    for query, expected_id in BENCHMARK_QUERIES:
        sources, _, _ = retrieve_relevant_chunks(store, query=query, top_k=k, enable_reranking=True)
        ranked_ids = [s.chunk_id for s in sources]
        if expected_id in ranked_ids:
            hits += 1
            rank = ranked_ids.index(expected_id) + 1
            rr_sum += 1.0 / rank
    n = len(BENCHMARK_QUERIES)
    return hits / n, rr_sum / n


def test_retrieval_recall_and_mrr_with_real_embeddings(tmp_path: Path):
    """Evaluate real SentenceTransformer + FAISS retrieval quality (Recall@3 and MRR)."""
    try:
        emb_mgr = get_embedding_manager()
        emb_mgr.get_embeddings()
    except Exception as exc:
        pytest.skip(f"HuggingFace embedding model unavailable offline: {exc}")

    store = VectorStoreManager(tmp_path / "eval_faiss", embedding_manager=emb_mgr)
    docs = [
        Document(
            page_content=text,
            metadata={"chunk_id": doc_id, "document_name": f"{doc_id}.md", "source": f"{doc_id}.md"},
        )
        for doc_id, text in CORPUS
    ]
    store.build_from_documents(docs)

    recall_at_1, _ = _compute_recall_and_mrr(store, k=1)
    recall_at_3, mrr = _compute_recall_and_mrr(store, k=3)

    assert recall_at_3 >= 0.85, f"Expected Recall@3 >= 0.85, got {recall_at_3:.3f}"
    assert recall_at_1 >= 0.70, f"Expected Recall@1 >= 0.70, got {recall_at_1:.3f}"
    assert mrr >= 0.80, f"Expected MRR >= 0.80, got {mrr:.3f}"
