"""Local storage helpers for uploaded documents."""

from dataclasses import dataclass
import json
from pathlib import Path
from uuid import UUID

from app.services.chunking import CHUNKS_DIR
from app.services.document_parser import (
    EXTRACTED_TEXT_DIR,
    ORIGINAL_DOCUMENTS_DIR,
)


BASE_DIR = Path(__file__).resolve().parents[2]
EMBEDDINGS_DIR = BASE_DIR / "data" / "user_uploads" / "embeddings"


@dataclass(frozen=True)
class DocumentInfo:
    """Metadata for a locally stored uploaded document."""

    document_id: str
    filename: str
    size_bytes: int


def list_documents() -> list[DocumentInfo]:
    """Return uploaded documents ordered by filename."""
    documents: list[DocumentInfo] = []
    if not ORIGINAL_DOCUMENTS_DIR.exists():
        return documents

    for path in sorted(ORIGINAL_DOCUMENTS_DIR.iterdir(), key=lambda item: item.name):
        if not path.is_file() or path.suffix == ".tmp":
            continue
        try:
            document_id = str(UUID(path.stem))
        except ValueError:
            continue
        filename = path.name.removeprefix(f"{document_id}")
        chunk_path = CHUNKS_DIR / f"{document_id}.jsonl"
        if chunk_path.is_file():
            with chunk_path.open("r", encoding="utf-8") as file:
                first_record = next((line for line in file if line.strip()), "")
            if first_record:
                metadata = json.loads(first_record).get("metadata", {})
                filename = str(metadata.get("source") or filename)

        documents.append(
            DocumentInfo(
                document_id=document_id,
                filename=filename,
                size_bytes=path.stat().st_size,
            )
        )
    return documents


def remove_document(document_id: str) -> bool:
    """Remove all local artifacts for one uploaded document."""
    normalized_id = str(UUID(document_id))
    removed = False

    for path in ORIGINAL_DOCUMENTS_DIR.glob(f"{normalized_id}.*"):
        if path.is_file():
            path.unlink()
            removed = True

    for directory, suffix in (
        (EXTRACTED_TEXT_DIR, ".md"),
        (CHUNKS_DIR, ".jsonl"),
        (EMBEDDINGS_DIR, ".jsonl"),
    ):
        path = directory / f"{normalized_id}{suffix}"
        if path.is_file():
            path.unlink()
            removed = True

    return removed
