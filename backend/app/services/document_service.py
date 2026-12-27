"""Knowledge-base document management and offline ingestion pipeline."""

from __future__ import annotations

import logging
import threading
import uuid
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.app.config import KB_STORAGE_DIR, METADATA_STORAGE_DIR, get_settings
from backend.app.core.vector_store import VectorStoreManager
from backend.app.models.schemas import DocumentMetadata, KnowledgeStatusResponse, utc_now_iso
from backend.app.utils.code_chunker import EXTENSION_TO_LANG, chunk_source_file
from backend.app.utils.file_utils import extract_text_from_file, read_json_file, write_json_file
from backend.app.utils.validators import MAX_KNOWLEDGE_FILE_BYTES, validate_knowledge_filename

logger = logging.getLogger(__name__)

KB_DOCS_DIR = KB_STORAGE_DIR / "files"
KB_INDEX_DIR = KB_STORAGE_DIR / "faiss_index"
KB_METADATA_FILE = METADATA_STORAGE_DIR / "knowledge_documents.json"


class DocumentService:
    """Handles document upload, text extraction, chunking, FAISS indexing, and deletion."""

    def __init__(self) -> None:
        KB_DOCS_DIR.mkdir(parents=True, exist_ok=True)
        KB_INDEX_DIR.mkdir(parents=True, exist_ok=True)
        self.vector_store = VectorStoreManager(KB_INDEX_DIR)
        self._lock = threading.Lock()

    def _load_metadata(self) -> List[DocumentMetadata]:
        raw = read_json_file(KB_METADATA_FILE, [])
        return [DocumentMetadata(**item) for item in raw]

    def _save_metadata(self, docs: List[DocumentMetadata]) -> None:
        write_json_file(KB_METADATA_FILE, [d.model_dump() for d in docs])

    def list_documents(self) -> List[DocumentMetadata]:
        return self._load_metadata()

    def get_document(self, document_id: str) -> Optional[DocumentMetadata]:
        for doc in self._load_metadata():
            if doc.document_id == document_id:
                return doc
        return None

    def _chunk_document(self, meta: DocumentMetadata) -> List[Document]:
        settings = get_settings()
        file_path = Path(meta.source_path)
        sections = extract_text_from_file(file_path)

        ext = file_path.suffix.lower()
        all_chunks: List[Document] = []

        if ext in EXTENSION_TO_LANG and ext != ".md" and ext != ".markdown":
            full_text = "\n\n".join(text for _, text in sections)
            return chunk_source_file(
                content=full_text,
                file_path=meta.filename,
                base_metadata={
                    "document_id": meta.document_id,
                    "document_name": meta.filename,
                    "source": meta.filename,
                    "section": "Source Code",
                },
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        chunk_idx = 0
        for section_label, section_text in sections:
            pieces = splitter.split_text(section_text)
            for piece in pieces:
                chunk_id = f"{meta.document_id}_c{chunk_idx}"
                doc = Document(
                    page_content=piece,
                    metadata={
                        "document_id": meta.document_id,
                        "document_name": meta.filename,
                        "source": f"{meta.filename} ({section_label})",
                        "section": section_label,
                        "file_type": meta.file_type,
                        "chunk_id": chunk_id,
                        "chunk_index": chunk_idx,
                    },
                )
                all_chunks.append(doc)
                chunk_idx += 1

        return all_chunks

    def upload_and_index(self, filename: str, content: bytes, auto_index: bool = True) -> DocumentMetadata:
        safe_name = validate_knowledge_filename(filename)
        if len(content) == 0:
            raise ValueError("Uploaded file is empty.")
        if len(content) > MAX_KNOWLEDGE_FILE_BYTES:
            raise ValueError(
                f"File '{safe_name}' exceeds the maximum allowed size of {MAX_KNOWLEDGE_FILE_BYTES // (1024 * 1024)} MB."
            )

        doc_id = f"doc_{uuid.uuid4().hex[:12]}"
        target_path = KB_DOCS_DIR / f"{doc_id}_{safe_name}"
        target_path.write_bytes(content)

        meta = DocumentMetadata(
            document_id=doc_id,
            filename=safe_name,
            file_type=Path(safe_name).suffix.lower(),
            size_bytes=len(content),
            status="uploaded",
            source_path=str(target_path),
        )

        # Validate extraction immediately so corrupted PDFs/binary files fail fast
        try:
            chunks = self._chunk_document(meta)
        except Exception:
            target_path.unlink(missing_ok=True)
            raise

        with self._lock:
            docs = self._load_metadata()
            if auto_index:
                try:
                    self.vector_store.add_documents(chunks)
                    meta.status = "indexed"
                    meta.chunk_count = len(chunks)
                    meta.indexed_at = utc_now_iso()
                except Exception as exc:
                    meta.status = "failed"
                    meta.error = str(exc)
            docs.append(meta)
            self._save_metadata(docs)

        return meta

    def reindex_all(self) -> KnowledgeStatusResponse:
        """Rebuild the entire knowledge-base FAISS index from stored documents."""
        with self._lock:
            docs = self._load_metadata()
            all_chunks: List[Document] = []
            updated_docs: List[DocumentMetadata] = []

            for doc in docs:
                path = Path(doc.source_path)
                if not path.exists():
                    doc.status = "failed"
                    doc.error = "Source file missing from storage."
                    doc.chunk_count = 0
                    updated_docs.append(doc)
                    continue
                try:
                    chunks = self._chunk_document(doc)
                    all_chunks.extend(chunks)
                    doc.status = "indexed"
                    doc.chunk_count = len(chunks)
                    doc.indexed_at = utc_now_iso()
                    doc.error = None
                except Exception as exc:
                    doc.status = "failed"
                    doc.chunk_count = 0
                    doc.error = str(exc)
                updated_docs.append(doc)

            if all_chunks:
                self.vector_store.build_from_documents(all_chunks)
            else:
                self.vector_store.clear()

            self._save_metadata(updated_docs)
        return self.get_status()

    def delete_document(self, document_id: str) -> bool:
        """Delete a document and rebuild the FAISS index without its chunks."""
        with self._lock:
            docs = self._load_metadata()
            target = next((d for d in docs if d.document_id == document_id), None)
            if target is None:
                return False

            Path(target.source_path).unlink(missing_ok=True)
            remaining = [d for d in docs if d.document_id != document_id]
            self._save_metadata(remaining)

        self.reindex_all()
        return True

    def get_status(self) -> KnowledgeStatusResponse:
        settings = get_settings()
        docs = self._load_metadata()
        indexed_docs = [d for d in docs if d.status == "indexed"]
        total_chunks = sum(d.chunk_count for d in indexed_docs)
        last_indexed_at = max((d.indexed_at for d in indexed_docs if d.indexed_at), default=None)

        vector_ready = self.vector_store.exists_on_disk()
        vector_count = self.vector_store.vector_count() if vector_ready else 0

        return KnowledgeStatusResponse(
            total_documents=len(docs),
            indexed_documents=len(indexed_docs),
            total_chunks=total_chunks,
            embedding_model=settings.embedding_model,
            vector_store_ready=vector_ready,
            index_size_vectors=vector_count,
            last_indexed_at=last_indexed_at,
        )


_document_service: Optional[DocumentService] = None


def get_document_service() -> DocumentService:
    global _document_service
    if _document_service is None:
        _document_service = DocumentService()
    return _document_service
