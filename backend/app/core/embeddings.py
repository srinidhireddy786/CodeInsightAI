"""Configurable Hugging Face Sentence Transformer embeddings manager."""

from __future__ import annotations

import logging
import threading
from typing import Optional

import torch
from langchain_huggingface import HuggingFaceEmbeddings

from backend.app.config import get_settings

logger = logging.getLogger(__name__)


def detect_compute_device(preferred: str = "auto") -> str:
    """Resolve optimal PyTorch device (cuda, mps, or cpu)."""
    if preferred and preferred != "auto":
        return preferred
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class EmbeddingManager:
    """Thread-safe lazy loader for HuggingFaceEmbeddings."""

    def __init__(self, model_name: Optional[str] = None, device: Optional[str] = None) -> None:
        settings = get_settings()
        self.model_name = model_name or settings.embedding_model
        self.device = detect_compute_device(device or settings.embedding_device)
        self._embeddings: Optional[HuggingFaceEmbeddings] = None
        self._lock = threading.Lock()
        self._load_error: Optional[str] = None

    def get_embeddings(self) -> HuggingFaceEmbeddings:
        with self._lock:
            if self._embeddings is not None:
                return self._embeddings
            try:
                logger.info(
                    "Loading HuggingFace embedding model '%s' on device '%s'",
                    self.model_name,
                    self.device,
                )
                try:
                    self._embeddings = HuggingFaceEmbeddings(
                        model_name=self.model_name,
                        model_kwargs={"device": self.device, "local_files_only": True},
                        encode_kwargs={"normalize_embeddings": True},
                    )
                except Exception:
                    self._embeddings = HuggingFaceEmbeddings(
                        model_name=self.model_name,
                        model_kwargs={"device": self.device},
                        encode_kwargs={"normalize_embeddings": True},
                    )
                self._load_error = None
                return self._embeddings
            except Exception as exc:
                self._load_error = str(exc)
                logger.exception("Failed to load embedding model '%s'", self.model_name)
                raise RuntimeError(
                    f"Unable to load embedding model '{self.model_name}': {exc}"
                ) from exc

    @property
    def is_loaded(self) -> bool:
        return self._embeddings is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def status(self) -> dict:
        return {
            "model_name": self.model_name,
            "device": self.device,
            "loaded": self.is_loaded,
            "error": self._load_error,
        }


_embedding_manager: Optional[EmbeddingManager] = None


def get_embedding_manager() -> EmbeddingManager:
    global _embedding_manager
    if _embedding_manager is None:
        _embedding_manager = EmbeddingManager()
    return _embedding_manager
