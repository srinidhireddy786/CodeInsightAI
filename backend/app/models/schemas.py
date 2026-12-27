"""Pydantic schemas for requests, responses, metadata, and system state."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TaskType(str, Enum):
    QUERY = "query"
    GENERATE = "generate"
    EXPLAIN = "explain"
    DEBUG = "debug"
    OPTIMIZE = "optimize"
    DOCUMENT = "document"
    REPOSITORY = "repository"


class ProviderType(str, Enum):
    LOCAL_HF = "local_hf"
    HF_INFERENCE = "hf_inference"
    OPENAI_COMPATIBLE = "openai_compatible"


class SourceReference(BaseModel):
    chunk_id: str
    source: str
    document_name: str
    section: Optional[str] = None
    score: float = 0.0
    rerank_score: Optional[float] = None
    snippet: str
    file_path: Optional[str] = None
    function_name: Optional[str] = None
    class_name: Optional[str] = None
    start_line: Optional[int] = None
    end_line: Optional[int] = None
    branch: Optional[str] = None
    commit_sha: Optional[str] = None


class AssistantRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=12000)
    code: Optional[str] = Field(default=None, max_length=30000)
    language: Optional[str] = Field(default="python", max_length=40)
    task_type: TaskType = TaskType.QUERY
    conversation_id: Optional[str] = None
    use_rag: bool = True
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    error_message: Optional[str] = Field(default=None, max_length=4000)


class AssistantResponse(BaseModel):
    conversation_id: str
    task_type: TaskType
    answer: str
    sources: List[SourceReference] = Field(default_factory=list)
    used_rag: bool
    context_sufficient: bool
    model_used: str
    provider: str
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    created_at: str = Field(default_factory=utc_now_iso)


class ConversationMessage(BaseModel):
    role: str  # user | assistant
    content: str
    code: Optional[str] = None
    task_type: Optional[str] = None
    language: Optional[str] = None
    sources: List[SourceReference] = Field(default_factory=list)
    timestamp: str = Field(default_factory=utc_now_iso)


class ConversationRecord(BaseModel):
    conversation_id: str
    title: str
    repository_id: Optional[str] = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    messages: List[ConversationMessage] = Field(default_factory=list)


class DocumentMetadata(BaseModel):
    document_id: str
    filename: str
    file_type: str
    size_bytes: int
    status: str  # uploaded | indexing | indexed | failed
    chunk_count: int = 0
    uploaded_at: str = Field(default_factory=utc_now_iso)
    indexed_at: Optional[str] = None
    error: Optional[str] = None
    source_path: str


class KnowledgeStatusResponse(BaseModel):
    total_documents: int
    indexed_documents: int
    total_chunks: int
    embedding_model: str
    vector_store_ready: bool
    index_size_vectors: int
    last_indexed_at: Optional[str] = None


class GitHubConnectRequest(BaseModel):
    url: str = Field(..., min_length=10, max_length=500)
    branch: Optional[str] = Field(default=None, max_length=120)
    github_token: Optional[str] = Field(default=None, max_length=300)
    auto_index: bool = True


class GitHubIndexRequest(BaseModel):
    repository_id: str
    branch: Optional[str] = None
    github_token: Optional[str] = None


class RepositoryRecord(BaseModel):
    repository_id: str
    owner: str
    name: str
    full_name: str
    url: str
    description: Optional[str] = None
    default_branch: str
    selected_branch: str
    branches: List[str] = Field(default_factory=list)
    language: Optional[str] = None
    stars: int = 0
    is_private: bool = False
    latest_commit_sha: Optional[str] = None
    indexed_commit_sha: Optional[str] = None
    status: str = "connected"  # connected | indexing | indexed | failed
    progress: int = 0
    total_files: int = 0
    processed_files: int = 0
    skipped_files: int = 0
    total_chunks: int = 0
    indexed_files: List[str] = Field(default_factory=list)
    connected_at: str = Field(default_factory=utc_now_iso)
    last_indexed_at: Optional[str] = None
    error: Optional[str] = None


class RepositoryQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=12000)
    file_path: Optional[str] = Field(default=None, max_length=500)
    conversation_id: Optional[str] = None
    top_k: Optional[int] = Field(default=None, ge=1, le=20)


class RepositoryAnalyzeRequest(BaseModel):
    analysis_type: str = Field(
        default="architecture",
        description=(
            "architecture | overview | folder_structure | entry_point | "
            "execution_flow | tech_stack | bugs | performance | duplicates | "
            "readme | how_to_run | new_module | custom"
        ),
    )
    custom_prompt: Optional[str] = Field(default=None, max_length=4000)
    target_file: Optional[str] = Field(default=None, max_length=500)
    top_k: Optional[int] = Field(default=8, ge=1, le=20)


class RepositoryQueryResponse(BaseModel):
    repository_id: str
    repository_name: str
    conversation_id: str
    answer: str
    sources: List[SourceReference] = Field(default_factory=list)
    context_sufficient: bool
    model_used: str
    provider: str
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    created_at: str = Field(default_factory=utc_now_iso)


class CandidateModelInfo(BaseModel):
    model_id: str
    family: str
    display_name: str
    parameter_size: str
    recommended_min_ram_gb: float
    local_feasible: bool
    description: str
    supported_providers: List[str]


class ModelSelectRequest(BaseModel):
    provider: ProviderType
    model_id: str
    load_now: bool = True
    api_base_url: Optional[str] = None
    api_key: Optional[str] = None
    hf_api_token: Optional[str] = None


class ModelsResponse(BaseModel):
    active_provider: str
    active_model_id: str
    model_loaded: bool
    loading_error: Optional[str] = None
    embedding_model: str
    hardware: Dict[str, Any]
    candidates: List[CandidateModelInfo]


class SystemStatusResponse(BaseModel):
    status: str
    app_name: str
    environment: str
    hardware: Dict[str, Any]
    llm: Dict[str, Any]
    embeddings: Dict[str, Any]
    knowledge_base: KnowledgeStatusResponse
    repositories_count: int
    indexed_repositories_count: int
    conversations_count: int
