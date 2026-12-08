"""Question answering orchestration for uploaded documents."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.services.memory import conversation_memory, normalize_history


BASE_DIR = Path(__file__).resolve().parents[2]
CHUNKS_DIR = BASE_DIR / "data" / "user_uploads" / "chunks"


def answer_document_question(
    document_id: str | None,
    question: str,
    top_k: int = 5,
    max_tokens: int = 512,
    chat_history: Sequence[dict[str, Any]] | None = None,
    session_id: str | None = None,
    memory_turns: int = 6,
) -> tuple[str, list[dict]]:
    """Retrieve context for one document and generate a grounded answer."""
    if not question.strip():
        raise ValueError("Question cannot be empty")
    if top_k < 1 or top_k > 20:
        raise ValueError("top_k must be between 1 and 20")

    if document_id:
        chunk_file = CHUNKS_DIR / f"{document_id}.jsonl"
        if not chunk_file.is_file():
            raise FileNotFoundError(f"Document chunks not found: {document_id}")
    elif not any(CHUNKS_DIR.glob("*.jsonl")):
        raise FileNotFoundError("No uploaded document chunks found")

    from scripts.generate_answer import contextualize_question, generate_answer
    from scripts.hybrid_retrieve import hybrid_search

    if chat_history is not None:
        history = normalize_history(chat_history, max_turns=memory_turns)
    elif session_id:
        history = conversation_memory.get_messages(session_id, max_turns=memory_turns)
    else:
        history = []

    search_query = contextualize_question(question, history) if history else question.strip()
    documents = hybrid_search(search_query, document_id, top_k=top_k)
    answer = generate_answer(
        question,
        documents,
        max_tokens=max_tokens,
        chat_history=history,
    )

    if session_id:
        conversation_memory.append_turn(session_id, question, answer)

    return answer, documents

