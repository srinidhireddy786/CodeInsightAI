"""Knowledge-Base REST API endpoints."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status

from backend.app.models.schemas import DocumentMetadata, KnowledgeStatusResponse
from backend.app.services.document_service import get_document_service

router = APIRouter(prefix="/api/knowledge", tags=["Knowledge Base"])


@router.post("/upload", response_model=DocumentMetadata, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    auto_index: bool = Query(default=True),
) -> DocumentMetadata:
    service = get_document_service()
    try:
        raw_bytes = await file.read()
        return service.upload_and_index(
            filename=file.filename or "",
            content=raw_bytes,
            auto_index=auto_index,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process uploaded document: {exc}",
        ) from exc


@router.get("/documents", response_model=List[DocumentMetadata])
def list_documents() -> List[DocumentMetadata]:
    return get_document_service().list_documents()


@router.delete("/documents/{document_id}")
def delete_document(document_id: str) -> dict:
    deleted = get_document_service().delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
    return {"deleted": True, "document_id": document_id}


@router.post("/index", response_model=KnowledgeStatusResponse)
def reindex_knowledge_base() -> KnowledgeStatusResponse:
    try:
        return get_document_service().reindex_all()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to re-index knowledge base: {exc}",
        ) from exc


@router.get("/status", response_model=KnowledgeStatusResponse)
def knowledge_status() -> KnowledgeStatusResponse:
    return get_document_service().get_status()
