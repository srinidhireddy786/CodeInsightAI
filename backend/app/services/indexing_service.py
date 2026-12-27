"""Code-aware repository indexing service managing isolated FAISS vector stores."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, List, Optional

from langchain_core.documents import Document

from backend.app.config import get_settings
from backend.app.core.vector_store import VectorStoreManager
from backend.app.models.schemas import RepositoryRecord, utc_now_iso
from backend.app.services.github_service import GitHubService, get_github_service
from backend.app.utils.code_chunker import chunk_source_file
from backend.app.utils.file_utils import clean_extracted_text
from backend.app.utils.security import safe_resolve_path

logger = logging.getLogger(__name__)


class IndexingService:
    """Downloads, parses, code-chunks, embeds, and indexes repositories into isolated FAISS stores."""

    def __init__(self, github_service: Optional[GitHubService] = None) -> None:
        self.github_service = github_service or get_github_service()

    def index_repository(
        self,
        repo: RepositoryRecord,
        repo_dir: Path,
        github_token: Optional[str] = None,
        progress_callback: Optional[Callable[[RepositoryRecord], None]] = None,
    ) -> RepositoryRecord:
        """Execute full repository download, code-aware chunking, and FAISS indexing."""
        settings = get_settings()
        files_dir = repo_dir / "files"
        index_dir = repo_dir / "faiss_index"

        repo.status = "indexing"
        repo.progress = 10
        repo.error = None
        if progress_callback:
            progress_callback(repo)

        try:
            # Refresh head commit SHA before downloading
            latest_info = self.github_service.fetch_repository_info(
                url=repo.url,
                branch=repo.selected_branch,
                token=github_token,
            )
            repo.latest_commit_sha = latest_info.get("latest_commit_sha")
            repo.branches = latest_info.get("branches") or repo.branches
            repo.progress = 25
            if progress_callback:
                progress_callback(repo)

            file_paths, skipped_count = self.github_service.download_repository_files(
                owner=repo.owner,
                repo=repo.name,
                branch=repo.selected_branch,
                target_dir=files_dir,
                token=github_token,
            )

            repo.total_files = len(file_paths)
            repo.skipped_files = skipped_count
            repo.processed_files = 0
            repo.indexed_files = file_paths
            repo.progress = 50
            if progress_callback:
                progress_callback(repo)

            if not file_paths:
                raise RuntimeError("No supported source or documentation files were found in this repository.")

            all_chunks: List[Document] = []
            for idx, rel_path in enumerate(file_paths, start=1):
                file_abs = safe_resolve_path(files_dir, rel_path)
                try:
                    raw_text = file_abs.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    continue

                cleaned = clean_extracted_text(raw_text)
                if not cleaned:
                    continue

                base_meta = {
                    "repository_id": repo.repository_id,
                    "repository_name": repo.full_name,
                    "source": rel_path,
                    "document_name": rel_path,
                    "branch": repo.selected_branch,
                    "commit_sha": repo.latest_commit_sha or "",
                }
                chunks = chunk_source_file(
                    content=cleaned,
                    file_path=rel_path,
                    base_metadata=base_meta,
                    chunk_size=max(settings.chunk_size, 1000),
                    chunk_overlap=settings.chunk_overlap,
                )
                all_chunks.extend(chunks)
                repo.processed_files = idx

            repo.progress = 80
            if progress_callback:
                progress_callback(repo)

            vector_store = VectorStoreManager(index_dir)
            vector_store.build_from_documents(all_chunks)

            repo.total_chunks = len(all_chunks)
            repo.indexed_commit_sha = repo.latest_commit_sha
            repo.status = "indexed"
            repo.progress = 100
            repo.last_indexed_at = utc_now_iso()
            repo.error = None
            if progress_callback:
                progress_callback(repo)
            return repo

        except Exception as exc:
            logger.exception("Repository indexing failed for %s", repo.full_name)
            repo.status = "failed"
            repo.error = str(exc)
            if progress_callback:
                progress_callback(repo)
            return repo


_indexing_service: Optional[IndexingService] = None


def get_indexing_service() -> IndexingService:
    global _indexing_service
    if _indexing_service is None:
        _indexing_service = IndexingService()
    return _indexing_service
