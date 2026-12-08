"""Chunk generation and JSONL persistence."""

from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parents[2]
CHUNKS_DIR = BASE_DIR / "data" / "user_uploads" / "chunks"


def prepare_chunk_records(
    document_id: str,
    filename: str,
    extension: str,
    chunks: Sequence[str | dict[str, Any]],
) -> list[dict[str, Any]]:
    """Create the JSON-compatible chunk records used by the RAG pipeline."""
    total_chunks = len(chunks)
    records: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks):
        if isinstance(chunk, dict):
            chunk_text = str(chunk.get("text", ""))
            page_no = chunk.get("page_no")
            page_numbers = chunk.get("page_numbers")
        else:
            chunk_text = str(chunk)
            page_no = None
            page_numbers = None

        metadata: dict[str, Any] = {
            "source": filename,
            "document_id": document_id,
            "chunk_id": index,
            "total_chunks": total_chunks,
            "file_type": extension.removeprefix("."),
            "parser": "docling",
        }
        if page_no is not None and not isinstance(page_no, bool):
            metadata["page_no"] = int(page_no)
        if page_numbers:
            normalized_pages = sorted({
                int(p) for p in page_numbers if not isinstance(p, bool)
            })
            if normalized_pages:
                metadata["page_numbers"] = normalized_pages
                metadata.setdefault("page_no", normalized_pages[0])

        records.append(
            {
                "id": f"{document_id}_chunk_{index}",
                "text": chunk_text,
                "metadata": metadata,
            }
        )
    return records


def save_chunks_jsonl(document_id: str, chunks: list[dict]) -> Path:
    """Atomically save chunk records as JSONL."""
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    file_path = CHUNKS_DIR / f"{document_id}.jsonl"
    temporary_path = CHUNKS_DIR / f"{document_id}.tmp"

    with temporary_path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    temporary_path.replace(file_path)
    return file_path
