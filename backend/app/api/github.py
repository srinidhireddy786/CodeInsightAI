"""GitHub Repository Analyzer REST API endpoints."""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, status

from backend.app.core.model_manager import ModelInferenceError
from backend.app.models.schemas import (
    GitHubConnectRequest,
    GitHubIndexRequest,
    RepositoryAnalyzeRequest,
    RepositoryQueryRequest,
    RepositoryQueryResponse,
    RepositoryRecord,
)
from backend.app.services.github_service import GitHubServiceError
from backend.app.services.repository_service import get_repository_service

router = APIRouter(prefix="/api/github", tags=["GitHub Analyzer"])


@router.post("/connect", response_model=RepositoryRecord, status_code=status.HTTP_201_CREATED)
def connect_repository(
    request: GitHubConnectRequest,
    background_tasks: BackgroundTasks,
) -> RepositoryRecord:
    service = get_repository_service()
    try:
        record = service.connect_repository(
            url=request.url,
            branch=request.branch,
            github_token=request.github_token,
        )
        if request.auto_index:
            record.status = "indexing"
            record.progress = 5
            service._upsert_repo(record)
            background_tasks.add_task(
                service.run_indexing,
                record.repository_id,
                record.selected_branch,
                request.github_token,
            )
        return record
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except GitHubServiceError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to connect repository: {exc}",
        ) from exc


@router.post("/index", response_model=RepositoryRecord)
def index_repository(
    request: GitHubIndexRequest,
    background_tasks: BackgroundTasks,
) -> RepositoryRecord:
    service = get_repository_service()
    repo = service.get_repository(request.repository_id)
    if repo is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Repository not found.")

    repo.status = "indexing"
    repo.progress = 5
    repo.error = None
    if request.branch:
        repo.selected_branch = request.branch
    service._upsert_repo(repo)

    background_tasks.add_task(
        service.run_indexing,
        request.repository_id,
        request.branch,
        request.github_token,
    )
    return repo


@router.get("/repositories", response_model=List[RepositoryRecord])
def list_repositories() -> List[RepositoryRecord]:
    return get_repository_service().list_repositories()


@router.get("/repository/{repository_id}", response_model=RepositoryRecord)
def get_repository(repository_id: str) -> RepositoryRecord:
    repo = get_repository_service().get_repository(repository_id)
    if repo is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Repository not found.")
    return repo


@router.get("/repository/{repository_id}/files")
def get_repository_files(repository_id: str) -> dict:
    service = get_repository_service()
    try:
        files = service.list_files(repository_id)
        return {"repository_id": repository_id, "count": len(files), "files": files}
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/repository/{repository_id}/file")
def get_repository_file_content(
    repository_id: str,
    path: str = Query(..., min_length=1),
) -> dict:
    service = get_repository_service()
    try:
        content = service.read_file_content(repository_id, path)
        return {"repository_id": repository_id, "path": path, "content": content}
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/repository/{repository_id}/updates")
def check_repository_updates(
    repository_id: str,
    github_token: Optional[str] = Query(default=None),
) -> dict:
    service = get_repository_service()
    try:
        return service.check_for_updates(repository_id, github_token=github_token)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except GitHubServiceError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc


@router.post("/repository/{repository_id}/query", response_model=RepositoryQueryResponse)
def query_repository(repository_id: str, request: RepositoryQueryRequest) -> RepositoryQueryResponse:
    service = get_repository_service()
    try:
        return service.query_repository(repository_id, request)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ModelInferenceError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.post("/repository/{repository_id}/analyze", response_model=RepositoryQueryResponse)
def analyze_repository(repository_id: str, request: RepositoryAnalyzeRequest) -> RepositoryQueryResponse:
    service = get_repository_service()
    try:
        return service.analyze_repository(repository_id, request)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ModelInferenceError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.post("/repository/{repository_id}/reindex", response_model=RepositoryRecord)
def reindex_repository(
    repository_id: str,
    background_tasks: BackgroundTasks,
    branch: Optional[str] = Query(default=None),
) -> RepositoryRecord:
    return index_repository(
        GitHubIndexRequest(repository_id=repository_id, branch=branch),
        background_tasks=background_tasks,
    )


@router.delete("/repository/{repository_id}")
def delete_repository(repository_id: str) -> dict:
    deleted = get_repository_service().disconnect_repository(repository_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Repository not found.")
    return {"deleted": True, "repository_id": repository_id}
