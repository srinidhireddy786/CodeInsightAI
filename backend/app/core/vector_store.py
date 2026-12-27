"""FAISS vector store management with persistent isolated namespaces."""

from __future__ import annotations

import logging
import shutil
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document

from backend.app.core.embeddings import EmbeddingManager, get_embedding_manager

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """Manages persistent FAISS indexes on disk (knowledge base + per-repo isolated stores)."""

    def __init__(
        self,
        index_dir: Path,
        embedding_manager: Optional[EmbeddingManager] = None,
    ) -> None:
        self.index_dir = index_dir
        self.embedding_manager = embedding_manager or get_embedding_manager()
        self._store: Optional[FAISS] = None
        self._lock = threading.Lock()

    def exists_on_disk(self) -> bool:
        return (self.index_dir / "index.faiss").exists() and (self.index_dir / "index.pkl").exists()

    def load(self) -> Optional[FAISS]:
        with self._lock:
            if self._store is not None:
                return self._store
            if not self.exists_on_disk():
                return None
            try:
                embeddings = self.embedding_manager.get_embeddings()
                self._store = FAISS.load_local(
                    str(self.index_dir),
                    embeddings,
                    allow_dangerous_deserialization=True,
                )
                return self._store
            except Exception as exc:
                logger.exception("Failed to load FAISS index from %s", self.index_dir)
                raise RuntimeError(f"Failed to load vector index at {self.index_dir}: {exc}") from exc

    def build_from_documents(self, documents: List[Document]) -> int:
        """Create a fresh FAISS index from documents and save it to disk."""
        if not documents:
            self.clear()
            return 0

        with self._lock:
            embeddings = self.embedding_manager.get_embeddings()
            self.index_dir.mkdir(parents=True, exist_ok=True)
            store = FAISS.from_documents(
                documents,
                embeddings,
                distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
            )
            store.save_local(str(self.index_dir))
            self._store = store
            return len(documents)

    def add_documents(self, documents: List[Document]) -> int:
        """Append documents to an existing FAISS index (or create one if missing)."""
        if not documents:
            return 0

        existing = self.load()
        with self._lock:
            if existing is None:
                embeddings = self.embedding_manager.get_embeddings()
                self.index_dir.mkdir(parents=True, exist_ok=True)
                store = FAISS.from_documents(
                    documents,
                    embeddings,
                    distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
                )
                store.save_local(str(self.index_dir))
                self._store = store
            else:
                existing.add_documents(documents)
                existing.save_local(str(self.index_dir))
                self._store = existing
            return len(documents)

    def similarity_search_with_scores(
        self,
        query: str,
        k: int = 5,
        metadata_filter: Optional[Dict[str, object]] = None,
    ) -> List[Tuple[Document, float]]:
        """Search FAISS index and return (Document, normalized_similarity_score) pairs."""
        store = self.load()
        if store is None:
            return []

        fetch_k = max(k * 3, k + 5) if metadata_filter else k
        results = store.similarity_search_with_score(query, k=fetch_k)

        filtered: List[Tuple[Document, float]] = []
        for doc, raw_score in results:
            if metadata_filter:
                if not all(doc.metadata.get(mk) == mv for mk, mv in metadata_filter.items()):
                    continue

            # For normalized embeddings with MAX_INNER_PRODUCT, raw_score is cosine similarity in [-1, 1]
            # Clamp cleanly to [0.0, 1.0] for UI/thresholding
            if store.distance_strategy == DistanceStrategy.MAX_INNER_PRODUCT:
                sim = max(0.0, min(1.0, float(raw_score)))
            else:
                # L2 distance fallback -> convert to bounded similarity
                sim = 1.0 / (1.0 + max(0.0, float(raw_score)))
            filtered.append((doc, round(sim, 4)))
            if len(filtered) >= k:
                break

        return filtered

    def vector_count(self) -> int:
        store = self.load()
        if store is None:
            return 0
        return int(store.index.ntotal)

    def clear(self) -> None:
        with self._lock:
            self._store = None
            if self.index_dir.exists():
                for item in self.index_dir.iterdir():
                    if item.name == ".gitkeep":
                        continue
                    if item.is_dir():
                        shutil.rmtree(item, ignore_errors=True)
                    else:
                        item.unlink(missing_ok=True)
