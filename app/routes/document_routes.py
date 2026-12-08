"""Document upload and processing endpoints."""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
import uuid

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, field_validator

from app.services.chunking import (
    prepare_chunk_records,
    save_chunks_jsonl,
)
from app.services.document_parser import (
    ALLOWED_EXTENSIONS,
    parse_document,
    save_original_document,
    save_extracted_markdown,
)
from app.services.document_storage import list_documents, remove_document
from app.services.memory import conversation_memory
from app.services.qa_service import answer_document_question


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])
public_router = APIRouter(tags=["documents"])

BASE_DIR = Path(__file__).resolve().parents[2]
MAX_FILE_SIZE = 20 * 1024 * 1024


def run_document_pipeline(document_id: str) -> dict[str, str]:
    """Generate embeddings and upload them for one document."""
    try:
        from scripts.generate_embeddings import main as generate_embeddings

        generate_embeddings(document_id)

        from scripts.upload_to_pinecone import main as upload_embeddings

        upload_embeddings(document_id)
    except Exception as error:
        raise RuntimeError(
            f"Automatic indexing failed: {type(error).__name__}: {error}"
        ) from error

    return {
        "embeddings": "completed",
        "pinecone": "completed",
        "ready_for_questions": "true",
    }


class ChatMessage(BaseModel):
    """One prior conversation turn passed as memory context."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class AskRequest(BaseModel):
    """Question submitted against uploaded documents."""

    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    max_tokens: int = Field(default=512, ge=64, le=2048)
    session_id: str | None = Field(default=None, max_length=128)
    history: list[ChatMessage] | None = None
    memory_turns: int = Field(default=6, ge=0, le=20)

    @field_validator("question")
    @classmethod
    def question_must_contain_text(cls, value: str) -> str:
        """Reject whitespace-only questions before retrieval."""
        value = value.strip()
        if not value:
            raise ValueError("Question cannot be empty")
        return value


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)) -> dict:
    """Validate, parse, chunk, and persist an uploaded document."""
    try:
        filename = Path(file.filename or "").name
        extension = Path(filename).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=400, detail="Unsupported file format")

        file_bytes = await file.read(MAX_FILE_SIZE + 1)

        if not file_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        if len(file_bytes) > MAX_FILE_SIZE:
            raise HTTPException(status_code=413, detail="File size exceeds 20 MB")

        document_id = str(uuid.uuid4())
        original_path = await run_in_threadpool(
            save_original_document,
            document_id,
            extension,
            file_bytes,
        )

        with TemporaryDirectory() as temp_dir:
            temp_file_path = Path(temp_dir) / f"document{extension}"
            temp_file_path.write_bytes(file_bytes)
            markdown_text, chunks_text = await run_in_threadpool(
                parse_document,
                temp_file_path,
            )

        if not markdown_text or not markdown_text.strip():
            raise HTTPException(
                status_code=400,
                detail="No extractable content found in document",
            )

        markdown_path = await run_in_threadpool(
            save_extracted_markdown,
            document_id,
            markdown_text,
        )

        if not chunks_text:
            raise HTTPException(
                status_code=400,
                detail="Unable to generate document chunks",
            )

        chunk_records = prepare_chunk_records(
            document_id=document_id,
            filename=filename,
            extension=extension,
            chunks=chunks_text,
        )
        chunks_path = await run_in_threadpool(
            save_chunks_jsonl,
            document_id,
            chunk_records,
        )

        pipeline = await run_in_threadpool(run_document_pipeline, document_id)

        logger.info(
            "Document processing completed: document_id=%s extension=%s "
            "size_bytes=%d chunks=%d",
            document_id,
            extension,
            len(file_bytes),
            len(chunk_records),
        )
        return {
            "status": "success",
            "message": "Document processed, indexed, and ready for questions",
            "document_id": document_id,
            "filename": filename,
            "parser": "docling",
            "total_characters": len(markdown_text),
            "total_chunks": len(chunk_records),
            "pipeline": pipeline,
            "artifacts": {
                "original_document": str(original_path.relative_to(BASE_DIR)),
                "extracted_markdown": str(markdown_path.relative_to(BASE_DIR)),
                "chunk_jsonl": str(chunks_path.relative_to(BASE_DIR)),
                "embeddings": str(
                    (BASE_DIR / "data" / "user_uploads" / "embeddings"
                     / f"{document_id}.jsonl").relative_to(BASE_DIR)
                ),
            },
        }
    except HTTPException:
        raise
    except RuntimeError as error:
        logger.exception("Automatic document indexing failed")
        raise HTTPException(status_code=502, detail=str(error)) from error
    except Exception:
        logger.exception("Document processing failed")
        raise HTTPException(
            status_code=500,
            detail="Document processing failed. Check server logs.",
        )
    finally:
        await file.close()


@public_router.post("/upload")
async def upload_document_public(file: UploadFile = File(...)) -> dict:
    """Expose document upload at the public API path."""
    return await upload_document(file)


@public_router.get("/list_documents")
async def list_uploaded_documents() -> dict:
    """List documents currently stored by the upload workflow."""
    documents = await run_in_threadpool(list_documents)
    logger.info("Listed uploaded documents: count=%d", len(documents))
    return {
        "status": "success",
        "documents": [
            {
                "document_id": document.document_id,
                "filename": document.filename,
                "size_bytes": document.size_bytes,
            }
            for document in documents
        ],
    }


@public_router.post("/ask_question")
async def ask_question(request: AskRequest) -> dict:
    """Answer a question using all uploaded documents."""
    try:
        history_payload = (
            [msg.model_dump() for msg in request.history]
            if request.history is not None
            else None
        )
        answer, documents = await run_in_threadpool(
            answer_document_question,
            None,
            request.question,
            request.top_k,
            request.max_tokens,
            history_payload,
            request.session_id,
            request.memory_turns,
        )
        logger.info("Question answered: scope=all sources=%d", len(documents))
        return {
            "status": "success",
            "session_id": request.session_id,
            "question": request.question,
            "answer": answer,
            "sources": [
                {
                    "document_id": document.get("document_id"),
                    "chunk_id": document.get("chunk_id"),
                    "page_no": document.get("page_no"),
                    "page_numbers": document.get("page_numbers", []),
                    "source": document.get("source", ""),
                    "text": document.get("text", ""),
                    "reranker_score": document.get("reranker_score"),
                }
                for document in documents
            ],
        }
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        logger.exception("Answer generation failed")
        raise HTTPException(status_code=502, detail=str(error)) from error
    except Exception:
        logger.exception("Question answering failed")
        raise HTTPException(
            status_code=500,
            detail="Question answering failed. Check server logs.",
        )


@router.post("/{document_id}/ask")
async def ask_document(
    document_id: str,
    request: AskRequest,
) -> dict:
    """Answer a question using only one uploaded document."""
    try:
        history_payload = (
            [msg.model_dump() for msg in request.history]
            if request.history is not None
            else None
        )
        answer, documents = await run_in_threadpool(
            answer_document_question,
            document_id,
            request.question,
            request.top_k,
            request.max_tokens,
            history_payload,
            request.session_id,
            request.memory_turns,
        )
        logger.info(
            "Question answered: document_id=%s sources=%d",
            document_id,
            len(documents),
        )
        return {
            "status": "success",
            "session_id": request.session_id,
            "document_id": document_id,
            "question": request.question,
            "answer": answer,
            "sources": [
                {
                    "document_id": document.get("document_id", document_id),
                    "chunk_id": document.get("chunk_id"),
                    "page_no": document.get("page_no"),
                    "page_numbers": document.get("page_numbers", []),
                    "source": document.get("source", ""),
                    "text": document.get("text", ""),
                    "reranker_score": document.get("reranker_score"),
                }
                for document in documents
            ],
        }
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        logger.exception("Answer generation failed for document %s", document_id)
        raise HTTPException(status_code=502, detail=str(error)) from error
    except Exception:
        logger.exception("Question answering failed for document %s", document_id)
        raise HTTPException(
            status_code=500,
            detail="Question answering failed. Check server logs.",
        )


@public_router.delete("/remove_document/{document_id}")
async def remove_uploaded_document(document_id: str) -> dict:
    """Remove a document and all locally generated artifacts."""
    try:
        removed = await run_in_threadpool(remove_document, document_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail="Invalid document_id") from error
    except OSError:
        logger.exception("Document removal failed for %s", document_id)
        raise HTTPException(
            status_code=500,
            detail="Document removal failed. Check server logs.",
        )

    if not removed:
        raise HTTPException(status_code=404, detail="Document not found")

    logger.info("Document removed: document_id=%s", document_id)
    return {
        "status": "success",
        "message": "Document removed successfully",
        "document_id": document_id,
    }


@public_router.get("/memory/{session_id}")
async def get_conversation_memory(session_id: str) -> dict:
    """Return stored conversation turns for a memory session."""
    history = await run_in_threadpool(conversation_memory.get_messages, session_id)
    return {
        "status": "success",
        "session_id": session_id,
        "turn_count": len(history) // 2,
        "history": history,
    }


@public_router.delete("/memory/{session_id}")
async def clear_conversation_memory(session_id: str) -> dict:
    """Clear stored conversation turns for a memory session."""
    cleared = await run_in_threadpool(conversation_memory.clear, session_id)
    return {
        "status": "success",
        "session_id": session_id,
        "cleared": cleared,
    }
