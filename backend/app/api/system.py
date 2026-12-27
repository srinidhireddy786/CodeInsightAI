"""System health, model catalog/selection, and status endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from backend.app.config import get_settings
from backend.app.core.embeddings import get_embedding_manager
from backend.app.core.model_manager import (
    ModelInferenceError,
    get_candidate_models,
    get_hardware_info,
    get_model_manager,
)
from backend.app.models.schemas import ModelSelectRequest, ModelsResponse, SystemStatusResponse
from backend.app.services.code_service import get_code_assistant_service
from backend.app.services.document_service import get_document_service
from backend.app.services.repository_service import get_repository_service

router = APIRouter(prefix="/api", tags=["System"])


@router.get("/health")
def health_check() -> dict:
    settings = get_settings()
    return {
        "status": "healthy",
        "app": settings.app_name,
        "environment": settings.app_env,
    }


@router.get("/models", response_model=ModelsResponse)
def list_models() -> ModelsResponse:
    settings = get_settings()
    hw = get_hardware_info()
    manager = get_model_manager()
    return ModelsResponse(
        active_provider=manager.provider.value,
        active_model_id=manager.model_id,
        model_loaded=manager.is_ready(),
        loading_error=manager.status().get("loading_error"),
        embedding_model=settings.embedding_model,
        hardware=hw,
        candidates=get_candidate_models(hw),
    )


@router.post("/models/select")
def select_model(request: ModelSelectRequest) -> dict:
    manager = get_model_manager()
    try:
        manager.configure(
            provider=request.provider,
            model_id=request.model_id,
            load_now=request.load_now,
            api_base_url=request.api_base_url,
            api_key=request.api_key,
            hf_api_token=request.hf_api_token,
        )
        return {"updated": True, "llm": manager.status()}
    except ModelInferenceError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to configure model: {exc}",
        ) from exc


@router.get("/system/status", response_model=SystemStatusResponse)
def system_status() -> SystemStatusResponse:
    settings = get_settings()
    hw = get_hardware_info()
    llm_status = get_model_manager().status()
    emb_status = get_embedding_manager().status()
    kb_status = get_document_service().get_status()
    repos = get_repository_service().list_repositories()
    convs = get_code_assistant_service().list_conversations()

    return SystemStatusResponse(
        status="operational",
        app_name=settings.app_name,
        environment=settings.app_env,
        hardware=hw,
        llm=llm_status,
        embeddings=emb_status,
        knowledge_base=kb_status,
        repositories_count=len(repos),
        indexed_repositories_count=sum(1 for r in repos if r.status == "indexed"),
        conversations_count=len(convs),
    )
