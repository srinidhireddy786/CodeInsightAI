"""AI Assistant REST API endpoints."""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query, status

from backend.app.core.model_manager import ModelInferenceError
from backend.app.models.schemas import (
    AssistantRequest,
    AssistantResponse,
    ConversationRecord,
    TaskType,
)
from backend.app.services.code_service import get_code_assistant_service

router = APIRouter(prefix="/api/assistant", tags=["AI Assistant"])


def _execute_task(request: AssistantRequest, forced_task: Optional[TaskType] = None) -> AssistantResponse:
    service = get_code_assistant_service()
    try:
        return service.handle_request(request, forced_task=forced_task)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ModelInferenceError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Assistant processing failed: {exc}",
        ) from exc


@router.post("/query", response_model=AssistantResponse)
def assistant_query(request: AssistantRequest) -> AssistantResponse:
    return _execute_task(request)


@router.post("/generate", response_model=AssistantResponse)
def assistant_generate(request: AssistantRequest) -> AssistantResponse:
    return _execute_task(request, forced_task=TaskType.GENERATE)


@router.post("/explain", response_model=AssistantResponse)
def assistant_explain(request: AssistantRequest) -> AssistantResponse:
    return _execute_task(request, forced_task=TaskType.EXPLAIN)


@router.post("/debug", response_model=AssistantResponse)
def assistant_debug(request: AssistantRequest) -> AssistantResponse:
    return _execute_task(request, forced_task=TaskType.DEBUG)


@router.post("/optimize", response_model=AssistantResponse)
def assistant_optimize(request: AssistantRequest) -> AssistantResponse:
    return _execute_task(request, forced_task=TaskType.OPTIMIZE)


@router.post("/document", response_model=AssistantResponse)
def assistant_document(request: AssistantRequest) -> AssistantResponse:
    return _execute_task(request, forced_task=TaskType.DOCUMENT)


@router.get("/history", response_model=List[ConversationRecord])
def assistant_history(repository_id: Optional[str] = Query(default=None)) -> List[ConversationRecord]:
    return get_code_assistant_service().list_conversations(repository_id=repository_id)


@router.get("/history/{conversation_id}", response_model=ConversationRecord)
def assistant_conversation_detail(conversation_id: str) -> ConversationRecord:
    conv = get_code_assistant_service().get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    return conv


@router.delete("/history/{conversation_id}")
def assistant_conversation_delete(conversation_id: str) -> dict:
    deleted = get_code_assistant_service().delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    return {"deleted": True, "conversation_id": conversation_id}
