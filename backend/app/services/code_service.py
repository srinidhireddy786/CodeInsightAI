"""AI assistant service managing coding tasks and persistent conversation history."""

from __future__ import annotations

import threading
import uuid
from typing import List, Optional

from backend.app.config import METADATA_STORAGE_DIR
from backend.app.core.rag_pipeline import RAGPipeline, get_rag_pipeline
from backend.app.models.schemas import (
    AssistantRequest,
    AssistantResponse,
    ConversationMessage,
    ConversationRecord,
    TaskType,
    utc_now_iso,
)
from backend.app.services.document_service import KB_INDEX_DIR
from backend.app.core.vector_store import VectorStoreManager
from backend.app.utils.file_utils import read_json_file, write_json_file
from backend.app.utils.validators import validate_query_text

CONVERSATIONS_FILE = METADATA_STORAGE_DIR / "conversations.json"


class CodeAssistantService:
    """Orchestrates the 5 core coding features + Q&A and stores multi-conversation history."""

    def __init__(self, rag_pipeline: Optional[RAGPipeline] = None) -> None:
        self.rag_pipeline = rag_pipeline or get_rag_pipeline()
        self.kb_store = VectorStoreManager(KB_INDEX_DIR)
        self._lock = threading.Lock()

    def _load_conversations(self) -> List[ConversationRecord]:
        raw = read_json_file(CONVERSATIONS_FILE, [])
        return [ConversationRecord(**item) for item in raw]

    def _save_conversations(self, conversations: List[ConversationRecord]) -> None:
        write_json_file(CONVERSATIONS_FILE, [c.model_dump() for c in conversations])

    def list_conversations(self, repository_id: Optional[str] = None) -> List[ConversationRecord]:
        convs = self._load_conversations()
        if repository_id is not None:
            convs = [c for c in convs if c.repository_id == repository_id]
        return sorted(convs, key=lambda c: c.updated_at, reverse=True)

    def get_conversation(self, conversation_id: str) -> Optional[ConversationRecord]:
        return next(
            (c for c in self._load_conversations() if c.conversation_id == conversation_id),
            None,
        )

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._lock:
            convs = self._load_conversations()
            filtered = [c for c in convs if c.conversation_id != conversation_id]
            if len(filtered) == len(convs):
                return False
            self._save_conversations(filtered)
            return True

    def append_exchange(
        self,
        conversation_id: Optional[str],
        title_seed: str,
        user_msg: ConversationMessage,
        assistant_msg: ConversationMessage,
        repository_id: Optional[str] = None,
    ) -> str:
        with self._lock:
            convs = self._load_conversations()
            cid = conversation_id or f"conv_{uuid.uuid4().hex[:10]}"
            existing = next((c for c in convs if c.conversation_id == cid), None)

            if existing is None:
                title = title_seed.strip().splitlines()[0][:60] or "New Session"
                existing = ConversationRecord(
                    conversation_id=cid,
                    title=title,
                    repository_id=repository_id,
                    messages=[user_msg, assistant_msg],
                )
                convs.append(existing)
            else:
                existing.messages.extend([user_msg, assistant_msg])
                existing.updated_at = utc_now_iso()

            self._save_conversations(convs)
            return cid

    def handle_request(self, request: AssistantRequest, forced_task: Optional[TaskType] = None) -> AssistantResponse:
        task_type = forced_task or request.task_type
        cleaned_query = validate_query_text(request.query)

        if task_type in {TaskType.EXPLAIN, TaskType.DEBUG, TaskType.OPTIMIZE, TaskType.DOCUMENT}:
            if not (request.code and request.code.strip()):
                raise ValueError(
                    f"Code input is required for '{task_type.value}' tasks. Please paste the source code."
                )

        result = self.rag_pipeline.run(
            query=cleaned_query,
            task_type=task_type,
            language=request.language or "python",
            code=request.code,
            error_message=request.error_message,
            use_rag=request.use_rag,
            top_k=request.top_k,
            vector_store=self.kb_store,
        )

        user_msg = ConversationMessage(
            role="user",
            content=cleaned_query,
            code=request.code,
            task_type=task_type.value,
            language=request.language,
        )
        assistant_msg = ConversationMessage(
            role="assistant",
            content=result["answer"],
            task_type=task_type.value,
            language=request.language,
            sources=result["sources"],
        )

        conv_id = self.append_exchange(
            conversation_id=request.conversation_id,
            title_seed=f"[{task_type.value.upper()}] {cleaned_query}",
            user_msg=user_msg,
            assistant_msg=assistant_msg,
        )

        return AssistantResponse(
            conversation_id=conv_id,
            task_type=task_type,
            answer=result["answer"],
            sources=result["sources"],
            used_rag=result["used_rag"],
            context_sufficient=result["context_sufficient"],
            model_used=result["model_used"],
            provider=result["provider"],
            retrieval_latency_ms=result["retrieval_latency_ms"],
            generation_latency_ms=result["generation_latency_ms"],
            total_latency_ms=result["total_latency_ms"],
        )


_code_service: Optional[CodeAssistantService] = None


def get_code_assistant_service() -> CodeAssistantService:
    global _code_service
    if _code_service is None:
        _code_service = CodeAssistantService()
    return _code_service
