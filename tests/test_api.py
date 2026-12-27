"""FastAPI REST endpoint integration tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services import document_service as doc_mod
from backend.app.services import code_service as code_mod
from backend.app.core import rag_pipeline as rag_mod
from tests.test_rag import FakeEmbeddingManager, StubModelManager


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Provide isolated storage and deterministic test embeddings/LLM for API route testing."""
    kb_dir = tmp_path / "kb"
    kb_files = kb_dir / "files"
    kb_idx = kb_dir / "faiss_index"
    meta_file = tmp_path / "kb_docs.json"
    conv_file = tmp_path / "convs.json"

    monkeypatch.setattr(doc_mod, "KB_DOCS_DIR", kb_files)
    monkeypatch.setattr(doc_mod, "KB_INDEX_DIR", kb_idx)
    monkeypatch.setattr(doc_mod, "KB_METADATA_FILE", meta_file)
    monkeypatch.setattr(code_mod, "CONVERSATIONS_FILE", conv_file)

    emb_mgr = FakeEmbeddingManager()
    stub_llm = StubModelManager()

    test_doc_service = doc_mod.DocumentService()
    test_doc_service.vector_store.embedding_manager = emb_mgr  # type: ignore[assignment]

    test_pipeline = rag_mod.RAGPipeline(
        kb_vector_store=test_doc_service.vector_store,
        model_manager=stub_llm,  # type: ignore[arg-type]
    )
    test_code_service = code_mod.CodeAssistantService(rag_pipeline=test_pipeline)
    test_code_service.kb_store = test_doc_service.vector_store

    monkeypatch.setattr(doc_mod, "_document_service", test_doc_service)
    monkeypatch.setattr(code_mod, "_code_service", test_code_service)
    monkeypatch.setattr(rag_mod, "_rag_pipeline", test_pipeline)

    with TestClient(app) as tc:
        yield tc


def test_health_models_and_system_status(client: TestClient):
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "healthy"

    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    families = {c["family"] for c in r_models.json()["candidates"]}
    assert {"Qwen2.5-Coder", "DeepSeek-Coder", "Code Llama"}.issubset(families)

    r_sys = client.get("/api/system/status")
    assert r_sys.status_code == 200
    assert r_sys.json()["status"] == "operational"


def test_knowledge_upload_list_status_and_delete(client: TestClient):
    # Reject unsupported file extension
    bad_upload = client.post(
        "/api/knowledge/upload",
        files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad_upload.status_code == 400

    # Upload valid markdown documentation
    good_upload = client.post(
        "/api/knowledge/upload",
        files={"file": ("python_guide.md", b"# Python Guide\nUse list comprehensions for concise iteration.", "text/markdown")},
    )
    assert good_upload.status_code == 201
    doc = good_upload.json()
    assert doc["status"] == "indexed"
    assert doc["chunk_count"] >= 1

    r_docs = client.get("/api/knowledge/documents")
    assert r_docs.status_code == 200
    assert len(r_docs.json()) == 1

    r_status = client.get("/api/knowledge/status")
    assert r_status.status_code == 200
    assert r_status.json()["indexed_documents"] == 1
    assert r_status.json()["index_size_vectors"] >= 1

    r_del = client.delete(f"/api/knowledge/documents/{doc['document_id']}")
    assert r_del.status_code == 200
    assert client.get("/api/knowledge/documents").json() == []


def test_assistant_endpoints_and_validation(client: TestClient):
    # Empty query rejected
    r_empty = client.post("/api/assistant/query", json={"query": "   "})
    assert r_empty.status_code == 400

    # Explain without code rejected
    r_no_code = client.post("/api/assistant/explain", json={"query": "Explain this"})
    assert r_no_code.status_code == 400

    # Upload doc then query with RAG
    client.post(
        "/api/knowledge/upload",
        files={"file": ("binary_search.md", b"Iterative binary search runs in O(log n) time.", "text/markdown")},
    )

    for endpoint, payload in [
        ("/api/assistant/query", {"query": "Explain binary search complexity", "use_rag": True}),
        ("/api/assistant/generate", {"query": "Write iterative binary search in Python", "language": "python"}),
        ("/api/assistant/explain", {"query": "Explain this", "code": "def f(x): return x * 2", "language": "python"}),
        ("/api/assistant/debug", {"query": "Fix off-by-one", "code": "for i in range(5): print(arr[i+1])", "language": "python"}),
        ("/api/assistant/optimize", {"query": "Optimize loop", "code": "s = ''\nfor x in items: s += x", "language": "python"}),
        ("/api/assistant/document", {"query": "Add docstrings", "code": "def add(a, b): return a + b", "language": "python"}),
    ]:
        resp = client.post(endpoint, json=payload)
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["answer"]
        assert data["conversation_id"].startswith("conv_")

    # History populated
    hist = client.get("/api/assistant/history")
    assert hist.status_code == 200
    assert len(hist.json()) == 6


def test_github_connect_validation(client: TestClient):
    bad = client.post("/api/github/connect", json={"url": "https://example.com/user/repo"})
    assert bad.status_code == 400
