"""Repository management, file browsing, and repository-level RAG Q&A / analysis."""

from __future__ import annotations

import shutil
import threading
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from backend.app.config import METADATA_STORAGE_DIR, REPO_STORAGE_DIR
from backend.app.core.rag_pipeline import RAGPipeline, get_rag_pipeline
from backend.app.core.vector_store import VectorStoreManager
from backend.app.models.schemas import (
    ConversationMessage,
    RepositoryAnalyzeRequest,
    RepositoryQueryRequest,
    RepositoryQueryResponse,
    RepositoryRecord,
    TaskType,
)
from backend.app.services.code_service import CodeAssistantService, get_code_assistant_service
from backend.app.services.github_service import GitHubService, get_github_service
from backend.app.services.indexing_service import IndexingService, get_indexing_service
from backend.app.utils.file_utils import read_json_file, write_json_file
from backend.app.utils.security import safe_resolve_path
from backend.app.utils.validators import validate_query_text

REPOSITORIES_FILE = METADATA_STORAGE_DIR / "repositories.json"

ANALYSIS_PROMPTS: Dict[str, str] = {
    "overview": "Explain this entire project: its high-level purpose, main components, and how everything fits together.",
    "architecture": "Describe the software architecture of this repository, including layers, modules, data flow, and design patterns.",
    "folder_structure": "Explain the folder structure and the purpose of each important file and directory in this repository.",
    "entry_point": "Identify the main entry point(s) of this project and trace the startup/execution flow.",
    "execution_flow": "Trace the end-to-end execution flow across modules when the application processes a typical request or command.",
    "tech_stack": "Identify all frameworks, libraries, APIs, and technologies used in this repository based on config and source files.",
    "bugs": "Inspect the retrieved repository code for potential bugs, edge-case errors, security issues, or error-handling gaps.",
    "performance": "Suggest concrete performance, memory, or scalability improvements for the retrieved repository code.",
    "duplicates": "Identify any duplicate logic, redundant helpers, or refactoring opportunities in the retrieved repository code.",
    "readme": "Generate a clear, accurate README.md for this repository covering overview, structure, setup, and usage based on the actual code.",
    "how_to_run": "Explain step-by-step how to install dependencies, configure environment variables, and run this project.",
    "new_module": "Design a new module or feature extension consistent with the existing architecture, conventions, and patterns of this repository.",
}


class RepositoryService:
    """Manages connected GitHub repositories, isolated vector indexes, and repository RAG."""

    def __init__(
        self,
        github_service: Optional[GitHubService] = None,
        indexing_service: Optional[IndexingService] = None,
        rag_pipeline: Optional[RAGPipeline] = None,
        code_service: Optional[CodeAssistantService] = None,
    ) -> None:
        self.github_service = github_service or get_github_service()
        self.indexing_service = indexing_service or get_indexing_service()
        self.rag_pipeline = rag_pipeline or get_rag_pipeline()
        self.code_service = code_service or get_code_assistant_service()
        self._lock = threading.Lock()

    def _load_repos(self) -> List[RepositoryRecord]:
        raw = read_json_file(REPOSITORIES_FILE, [])
        return [RepositoryRecord(**item) for item in raw]

    def _save_repos(self, repos: List[RepositoryRecord]) -> None:
        write_json_file(REPOSITORIES_FILE, [r.model_dump() for r in repos])

    def _upsert_repo(self, updated: RepositoryRecord) -> None:
        with self._lock:
            repos = self._load_repos()
            for idx, r in enumerate(repos):
                if r.repository_id == updated.repository_id:
                    repos[idx] = updated
                    break
            else:
                repos.append(updated)
            self._save_repos(repos)

    def repo_dir(self, repository_id: str) -> Path:
        return safe_resolve_path(REPO_STORAGE_DIR, repository_id)

    def list_repositories(self) -> List[RepositoryRecord]:
        repos = self._load_repos()
        return sorted(repos, key=lambda r: r.connected_at, reverse=True)

    def get_repository(self, repository_id: str) -> Optional[RepositoryRecord]:
        return next((r for r in self._load_repos() if r.repository_id == repository_id), None)

    def connect_repository(
        self,
        url: str,
        branch: Optional[str] = None,
        github_token: Optional[str] = None,
    ) -> RepositoryRecord:
        info = self.github_service.fetch_repository_info(
            url=url,
            branch=branch,
            token=github_token,
        )

        # Reuse existing record if same full_name & selected_branch
        existing = next(
            (
                r
                for r in self._load_repos()
                if r.full_name.lower() == info["full_name"].lower()
                and r.selected_branch == info["selected_branch"]
            ),
            None,
        )
        if existing is not None:
            existing.description = info["description"]
            existing.branches = info["branches"]
            existing.stars = info["stars"]
            existing.language = info["language"]
            existing.latest_commit_sha = info["latest_commit_sha"]
            self._upsert_repo(existing)
            return existing

        repo_id = f"repo_{uuid.uuid4().hex[:12]}"
        record = RepositoryRecord(
            repository_id=repo_id,
            owner=info["owner"],
            name=info["name"],
            full_name=info["full_name"],
            url=info["url"],
            description=info["description"],
            default_branch=info["default_branch"],
            selected_branch=info["selected_branch"],
            branches=info["branches"],
            language=info["language"],
            stars=info["stars"],
            is_private=info["is_private"],
            latest_commit_sha=info["latest_commit_sha"],
            status="connected",
        )
        self._upsert_repo(record)
        return record

    def run_indexing(
        self,
        repository_id: str,
        branch: Optional[str] = None,
        github_token: Optional[str] = None,
    ) -> RepositoryRecord:
        repo = self.get_repository(repository_id)
        if repo is None:
            raise KeyError(f"Repository '{repository_id}' not found.")

        if branch and branch != repo.selected_branch:
            repo.selected_branch = branch
            self._upsert_repo(repo)

        return self.indexing_service.index_repository(
            repo=repo,
            repo_dir=self.repo_dir(repository_id),
            github_token=github_token,
            progress_callback=self._upsert_repo,
        )

    def check_for_updates(self, repository_id: str, github_token: Optional[str] = None) -> dict:
        repo = self.get_repository(repository_id)
        if repo is None:
            raise KeyError(f"Repository '{repository_id}' not found.")
        info = self.github_service.fetch_repository_info(
            url=repo.url,
            branch=repo.selected_branch,
            token=github_token,
        )
        latest_sha = info.get("latest_commit_sha")
        repo.latest_commit_sha = latest_sha
        repo.branches = info.get("branches") or repo.branches
        self._upsert_repo(repo)
        return {
            "repository_id": repository_id,
            "selected_branch": repo.selected_branch,
            "indexed_commit_sha": repo.indexed_commit_sha,
            "latest_commit_sha": latest_sha,
            "has_updates": bool(latest_sha and repo.indexed_commit_sha and latest_sha != repo.indexed_commit_sha),
        }

    def list_files(self, repository_id: str) -> List[str]:
        repo = self.get_repository(repository_id)
        if repo is None:
            raise KeyError(f"Repository '{repository_id}' not found.")
        return repo.indexed_files

    def read_file_content(self, repository_id: str, rel_path: str) -> str:
        repo = self.get_repository(repository_id)
        if repo is None:
            raise KeyError(f"Repository '{repository_id}' not found.")

        files_dir = self.repo_dir(repository_id) / "files"
        target = safe_resolve_path(files_dir, rel_path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError(f"File '{rel_path}' is not in the indexed repository snapshot.")
        return target.read_text(encoding="utf-8", errors="replace")

    def query_repository(self, repository_id: str, request: RepositoryQueryRequest) -> RepositoryQueryResponse:
        repo = self.get_repository(repository_id)
        if repo is None:
            raise KeyError(f"Repository '{repository_id}' not found.")

        index_dir = self.repo_dir(repository_id) / "faiss_index"
        vector_store = VectorStoreManager(index_dir)
        if not vector_store.exists_on_disk():
            raise RuntimeError(
                f"Repository '{repo.full_name}' has not been indexed yet. Please index it first."
            )

        cleaned_query = validate_query_text(request.query)
        metadata_filter = {"file_path": request.file_path} if request.file_path else None

        overview = (
            f"Repository: {repo.full_name} | Branch: {repo.selected_branch} | "
            f"Primary Language: {repo.language or 'Unknown'} | "
            f"Indexed Files ({repo.total_files}): {', '.join(repo.indexed_files[:35])}"
        )

        result = self.rag_pipeline.run(
            query=cleaned_query,
            task_type=TaskType.REPOSITORY,
            use_rag=True,
            top_k=request.top_k or 6,
            vector_store=vector_store,
            metadata_filter=metadata_filter,
            repo_name=repo.full_name,
            branch=repo.selected_branch,
            repo_overview=overview,
            untrusted_repo_mode=True,
        )

        user_msg = ConversationMessage(
            role="user",
            content=cleaned_query,
            task_type=TaskType.REPOSITORY.value,
        )
        assistant_msg = ConversationMessage(
            role="assistant",
            content=result["answer"],
            task_type=TaskType.REPOSITORY.value,
            sources=result["sources"],
        )
        conv_id = self.code_service.append_exchange(
            conversation_id=request.conversation_id,
            title_seed=f"[{repo.name}] {cleaned_query}",
            user_msg=user_msg,
            assistant_msg=assistant_msg,
            repository_id=repository_id,
        )

        return RepositoryQueryResponse(
            repository_id=repository_id,
            repository_name=repo.full_name,
            conversation_id=conv_id,
            answer=result["answer"],
            sources=result["sources"],
            context_sufficient=result["context_sufficient"],
            model_used=result["model_used"],
            provider=result["provider"],
            retrieval_latency_ms=result["retrieval_latency_ms"],
            generation_latency_ms=result["generation_latency_ms"],
            total_latency_ms=result["total_latency_ms"],
        )

    def analyze_repository(self, repository_id: str, request: RepositoryAnalyzeRequest) -> RepositoryQueryResponse:
        prompt_text = ANALYSIS_PROMPTS.get(request.analysis_type)
        if request.analysis_type == "custom":
            if not request.custom_prompt or not request.custom_prompt.strip():
                raise ValueError("custom_prompt is required when analysis_type='custom'.")
            prompt_text = request.custom_prompt.strip()
        elif prompt_text is None:
            raise ValueError(
                f"Unsupported analysis_type '{request.analysis_type}'. "
                f"Supported: {', '.join(list(ANALYSIS_PROMPTS.keys()) + ['custom'])}"
            )

        if request.custom_prompt and request.analysis_type != "custom":
            prompt_text = f"{prompt_text}\nAdditional focus: {request.custom_prompt.strip()}"

        return self.query_repository(
            repository_id=repository_id,
            request=RepositoryQueryRequest(
                query=prompt_text,
                file_path=request.target_file,
                top_k=request.top_k,
            ),
        )

    def disconnect_repository(self, repository_id: str) -> bool:
        with self._lock:
            repos = self._load_repos()
            remaining = [r for r in repos if r.repository_id != repository_id]
            if len(remaining) == len(repos):
                return False
            self._save_repos(remaining)

        target_dir = self.repo_dir(repository_id)
        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        return True


_repository_service: Optional[RepositoryService] = None


def get_repository_service() -> RepositoryService:
    global _repository_service
    if _repository_service is None:
        _repository_service = RepositoryService()
    return _repository_service
