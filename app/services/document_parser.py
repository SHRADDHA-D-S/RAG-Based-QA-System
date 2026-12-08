"""Docling document parsing and extracted-text persistence."""

from pathlib import Path
from typing import Any

from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter
from docling_core.transforms.chunker.tokenizer.huggingface import (
    HuggingFaceTokenizer,
)
from transformers import AutoTokenizer


BASE_DIR = Path(__file__).resolve().parents[2]
ORIGINAL_DOCUMENTS_DIR = BASE_DIR / "data" / "user_uploads" / "original"
EXTRACTED_TEXT_DIR = BASE_DIR / "data" / "user_uploads" / "extracted_text"

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".pptx",
    ".xlsx",
    ".html",
    ".htm",
    ".md",
    ".txt",
}

_converter: DocumentConverter | None = None
_chunker: HybridChunker | None = None


def _get_converter() -> DocumentConverter:
    global _converter
    if _converter is None:
        _converter = DocumentConverter()
    return _converter


def _get_chunker() -> HybridChunker:
    global _chunker
    if _chunker is None:
        tokenizer = AutoTokenizer.from_pretrained(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
        _chunker = HybridChunker(
            tokenizer=HuggingFaceTokenizer(
                tokenizer=tokenizer,
                max_tokens=400,
            ),
            merge_peers=True,
            repeat_table_header=True,
        )
    return _chunker


def extract_chunk_page_numbers(chunk: Any) -> list[int]:
    """Extract sorted unique 1-based page numbers from a Docling chunk."""
    meta = getattr(chunk, "meta", None)
    doc_items = getattr(meta, "doc_items", None) or []
    pages: set[int] = set()
    for item in doc_items:
        for prov in getattr(item, "prov", None) or []:
            page_no = getattr(prov, "page_no", None)
            if isinstance(page_no, int) and not isinstance(page_no, bool):
                pages.add(page_no)
    return sorted(pages)


def parse_document(file_path: Path) -> tuple[str, list[dict[str, Any]]]:
    """Convert a document once and return Markdown plus structured chunks with page metadata."""
    result = _get_converter().convert(str(file_path))
    markdown_text = result.document.export_to_markdown()
    chunker = _get_chunker()
    chunks: list[dict[str, Any]] = []
    for chunk in chunker.chunk(result.document):
        contextualized = chunker.contextualize(chunk).strip()
        if not contextualized:
            continue
        page_numbers = extract_chunk_page_numbers(chunk)
        chunk_data: dict[str, Any] = {"text": contextualized}
        if page_numbers:
            chunk_data["page_no"] = page_numbers[0]
            chunk_data["page_numbers"] = page_numbers
        chunks.append(chunk_data)
    return markdown_text, chunks


def save_original_document(
    document_id: str,
    extension: str,
    file_bytes: bytes,
) -> Path:
    """Atomically save the uploaded document using its generated ID."""
    ORIGINAL_DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    file_path = ORIGINAL_DOCUMENTS_DIR / f"{document_id}{extension}"
    temporary_path = ORIGINAL_DOCUMENTS_DIR / f"{document_id}.tmp"
    temporary_path.write_bytes(file_bytes)
    temporary_path.replace(file_path)
    return file_path


def save_extracted_markdown(document_id: str, markdown_text: str) -> Path:
    """Atomically save extracted Markdown for a document."""
    EXTRACTED_TEXT_DIR.mkdir(parents=True, exist_ok=True)
    file_path = EXTRACTED_TEXT_DIR / f"{document_id}.md"
    temporary_path = EXTRACTED_TEXT_DIR / f"{document_id}.tmp"
    temporary_path.write_text(markdown_text, encoding="utf-8")
    temporary_path.replace(file_path)
    return file_path
