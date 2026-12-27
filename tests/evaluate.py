"""Evaluation harness for CodeInsight AI: Retrieval (Recall@k, MRR), Latency, RAG vs No-RAG, Code Gen Pass@1."""

from __future__ import annotations

import argparse
import re
import tempfile
import time
from pathlib import Path
from typing import Dict, List

from langchain_core.documents import Document

from backend.app.core.embeddings import get_embedding_manager
from backend.app.core.model_manager import get_model_manager
from backend.app.core.rag_pipeline import RAGPipeline
from backend.app.core.retrieval import retrieve_relevant_chunks
from backend.app.core.vector_store import VectorStoreManager
from backend.app.models.schemas import TaskType
from backend.app.utils.code_chunker import chunk_source_file
from tests.test_retrieval import BENCHMARK_QUERIES, CORPUS


def evaluate_retrieval() -> Dict[str, float]:
    emb_mgr = get_embedding_manager()
    emb_mgr.get_embeddings()  # Warm up model before timing queries

    with tempfile.TemporaryDirectory() as tmp:
        store = VectorStoreManager(Path(tmp) / "faiss_eval", embedding_manager=emb_mgr)
        docs = [
            Document(
                page_content=text,
                metadata={"chunk_id": doc_id, "document_name": f"{doc_id}.md", "source": f"{doc_id}.md"},
            )
            for doc_id, text in CORPUS
        ]
        t_idx_start = time.perf_counter()
        store.build_from_documents(docs)
        indexing_ms = (time.perf_counter() - t_idx_start) * 1000

        latencies: List[float] = []
        r1 = r3 = r5 = 0
        mrr = 0.0

        for query, expected_id in BENCHMARK_QUERIES:
            t0 = time.perf_counter()
            sources, _, _ = retrieve_relevant_chunks(store, query=query, top_k=5, enable_reranking=True)
            latencies.append((time.perf_counter() - t0) * 1000)

            ids = [s.chunk_id for s in sources]
            if expected_id in ids[:1]:
                r1 += 1
            if expected_id in ids[:3]:
                r3 += 1
            if expected_id in ids[:5]:
                r5 += 1
            if expected_id in ids:
                mrr += 1.0 / (ids.index(expected_id) + 1)

        n = len(BENCHMARK_QUERIES)
        return {
            "num_queries": n,
            "indexing_time_ms": round(indexing_ms, 2),
            "avg_retrieval_latency_ms": round(sum(latencies) / n, 2),
            "recall_at_1": round(r1 / n, 4),
            "recall_at_3": round(r3 / n, 4),
            "recall_at_5": round(r5 / n, 4),
            "mrr": round(mrr / n, 4),
        }


def evaluate_repo_chunking_and_retrieval() -> Dict[str, object]:
    sample_files = {
        "app/main.py": "from app.auth import verify_token\ndef start_server():\n    return verify_token('demo')\n",
        "app/auth.py": "def verify_token(token: str) -> bool:\n    return token.startswith('demo')\n",
        "app/db.py": "class DatabasePool:\n    def connect(self, dsn: str):\n        return f'connected:{dsn}'\n",
    }
    emb_mgr = get_embedding_manager()
    with tempfile.TemporaryDirectory() as tmp:
        t0 = time.perf_counter()
        chunks: List[Document] = []
        for path, code in sample_files.items():
            chunks.extend(
                chunk_source_file(
                    code,
                    file_path=path,
                    base_metadata={"repository_id": "eval_repo", "source": path, "document_name": path},
                )
            )
        store = VectorStoreManager(Path(tmp) / "repo_idx", embedding_manager=emb_mgr)
        store.build_from_documents(chunks)
        repo_index_ms = (time.perf_counter() - t0) * 1000

        sources, _, sufficient = retrieve_relevant_chunks(
            store,
            query="Where is verify_token implemented?",
            top_k=2,
            untrusted_repo_mode=True,
        )
        top_file = sources[0].file_path if sources else None
        return {
            "repo_chunks_created": len(chunks),
            "repo_indexing_ms": round(repo_index_ms, 2),
            "top_retrieved_file": top_file,
            "expected_file_hit": top_file == "app/auth.py",
            "context_sufficient": sufficient,
        }


def evaluate_llm_and_codegen() -> Dict[str, object]:
    """Run live Transformer LLM evaluation: RAG vs No-RAG grounding & Python codegen Pass@1."""
    emb_mgr = get_embedding_manager()
    model_mgr = get_model_manager()
    model_mgr.load_local_model()

    with tempfile.TemporaryDirectory() as tmp:
        store = VectorStoreManager(Path(tmp) / "llm_eval", embedding_manager=emb_mgr)
        # Custom internal API fact unknown to pretrained weights
        store.build_from_documents([
            Document(
                page_content=(
                    "Internal AuthSDK v4.2 specification: Call `AuthSDK.mint_ephemeral_key(ttl_seconds=900, scope='repo:read')` "
                    "to issue a temporary token. The legacy `create_token()` method was removed in v4.0."
                ),
                metadata={"chunk_id": "authsdk_1", "document_name": "authsdk_v4.md", "source": "authsdk_v4.md"},
            )
        ])

        pipeline = RAGPipeline(kb_vector_store=store, model_manager=model_mgr)

        q = "In Internal AuthSDK v4.2, which exact method and parameters issue a temporary token?"
        no_rag = pipeline.run(query=q, task_type=TaskType.QUERY, use_rag=False)
        with_rag = pipeline.run(query=q, task_type=TaskType.QUERY, use_rag=True)

        # Code Generation Pass@1 check on binary search
        gen = pipeline.run(
            query="Write a Python function named `binary_search(arr, target)` using iterative binary search returning the index or -1.",
            task_type=TaskType.GENERATE,
            language="python",
            use_rag=False,
        )
        code_blocks = re.findall(r"```(?:python)?\n([\s\S]*?)```", gen["answer"])
        passed = False
        if code_blocks:
            ns: dict = {}
            try:
                exec(code_blocks[0], ns)  # Evaluated in controlled benchmark test only
                fn = ns.get("binary_search")
                if callable(fn):
                    passed = (
                        fn([1, 3, 5, 7, 9], 7) == 3
                        and fn([1, 3, 5, 7, 9], 2) == -1
                        and fn([], 1) == -1
                    )
            except Exception:
                passed = False

        return {
            "model_used": model_mgr.model_id,
            "no_rag_contains_exact_api": "mint_ephemeral_key" in no_rag["answer"],
            "with_rag_contains_exact_api": "mint_ephemeral_key" in with_rag["answer"],
            "with_rag_total_latency_ms": with_rag["total_latency_ms"],
            "codegen_binary_search_pass_at_1": passed,
            "codegen_latency_ms": gen["total_latency_ms"],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CodeInsight AI evaluation metrics.")
    parser.add_argument("--with-llm", action="store_true", help="Also run live Transformer LLM evaluation.")
    args = parser.parse_args()

    print("=== 1. Retrieval Evaluation (SentenceTransformers + FAISS) ===")
    ret_metrics = evaluate_retrieval()
    for k, v in ret_metrics.items():
        print(f"  {k}: {v}")

    print("\n=== 2. Repository AST Chunking & Retrieval Evaluation ===")
    repo_metrics = evaluate_repo_chunking_and_retrieval()
    for k, v in repo_metrics.items():
        print(f"  {k}: {v}")

    if args.with_llm:
        print("\n=== 3. Live Transformer LLM Evaluation (RAG vs No-RAG & CodeGen Pass@1) ===")
        llm_metrics = evaluate_llm_and_codegen()
        for k, v in llm_metrics.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
