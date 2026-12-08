
import logging
import os
import time
import requests
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

load_dotenv()

API_KEY = os.getenv("NVIDIA_API_KEY")
CHAT_MODEL = os.getenv("NVIDIA_CHAT_MODEL", "nvidia/nemotron-3.5-bolt-e4b")
CHAT_URL = "https://integrate.api.nvidia.com/v1/chat/completions"


def _format_page_label(doc: dict) -> str:
    """Format page number or range from retrieved chunk metadata."""
    page_numbers = doc.get("page_numbers") or []
    page_no = doc.get("page_no")
    if isinstance(page_numbers, list) and len(page_numbers) > 1:
        return f"Pages {page_numbers[0]}-{page_numbers[-1]}"
    if isinstance(page_numbers, list) and len(page_numbers) == 1:
        return f"Page {page_numbers[0]}"
    if page_no is not None:
        return f"Page {page_no}"
    return ""


def _post_chat_completion(messages, max_tokens=512, max_retries=2):
    """Send a chat completion request to NVIDIA's API and return text content."""
    if not API_KEY:
        raise ValueError("NVIDIA_API_KEY is missing from .env")

    payload = {
        "model": CHAT_MODEL,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }

    last_error = None

    for attempt in range(max_retries + 1):
        try:
            response = requests.post(
                CHAT_URL,
                headers=headers,
                json=payload,
                timeout=(15, 180),
            )

            if not response.ok:
                error_message = (
                    f"NVIDIA API returned HTTP {response.status_code}: "
                    f"{response.text[:1000]}"
                )

                # Retry temporary server errors and rate limits.
                if response.status_code == 429 or response.status_code >= 500:
                    last_error = error_message
                    if attempt < max_retries:
                        time.sleep(2 ** attempt)
                        continue

                raise RuntimeError(error_message)

            data = response.json()
            choices = data.get("choices", [])

            if not choices:
                raise RuntimeError(
                    f"NVIDIA returned no choices: {data}"
                )

            message = choices[0].get("message", {})
            answer = message.get("content")

            if isinstance(answer, str) and answer.strip():
                return answer.strip()

            # Some models may return content in a different structure.
            if isinstance(answer, list):
                text_parts = [
                    item.get("text", "")
                    for item in answer
                    if isinstance(item, dict)
                ]
                answer = " ".join(part for part in text_parts if part)

                if answer.strip():
                    return answer.strip()

            raise RuntimeError(
                "The API returned HTTP 200 but no usable answer. "
                f"Response: {data}"
            )

        except (requests.exceptions.Timeout,
                requests.exceptions.ConnectionError) as exc:
            last_error = str(exc)

            if attempt < max_retries:
                time.sleep(2 ** attempt)
                continue

            raise RuntimeError(
                f"NVIDIA API request failed after retries: {last_error}"
            ) from exc

    raise RuntimeError(
        f"Could not generate an answer: {last_error}"
    )


def contextualize_question(question, chat_history=None, max_retries=1):
    """Rewrite a follow-up question into a standalone search query using history."""
    if not question or not question.strip():
        return question
    if not chat_history:
        return question.strip()

    history_lines = []
    for turn in chat_history[-8:]:
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            speaker = "User" if role == "user" else "Assistant"
            history_lines.append(f"{speaker}: {content[:500]}")

    if not history_lines:
        return question.strip()

    messages = [
        {
            "role": "system",
            "content": (
                "Given the conversation history and the latest user question, "
                "rewrite the question into a standalone search query that can be "
                "understood without the conversation history. Do NOT answer the "
                "question. If the question is already standalone, return it unchanged."
            ),
        },
        {
            "role": "user",
            "content": (
                "Conversation history:\n"
                + "\n".join(history_lines)
                + f"\n\nLatest question: {question.strip()}\nStandalone search query:"
            ),
        },
    ]

    try:
        rewritten = _post_chat_completion(
            messages,
            max_tokens=128,
            max_retries=max_retries,
        )
        return rewritten or question.strip()
    except Exception as error:
        logger.warning(
            "Question contextualization failed; using original question "
            "(error_type=%s)",
            type(error).__name__,
        )
        return question.strip()


def generate_answer(
    question,
    retrieved_docs,
    max_retries=2,
    max_tokens=512,
    chat_history=None,
):
    """
    Generate a short answer using retrieved context, optional conversation
    memory, and NVIDIA's chat API.

    Args:
        question (str): User's question.
        retrieved_docs (list[dict]): Retrieved documents containing text.
        max_retries (int): Number of retries after a failed request.
        max_tokens (int): Maximum response tokens.
        chat_history (list[dict] | None): Prior conversation turns.

    Returns:
        str: Generated answer.

    Raises:
        ValueError: If the API key or question is missing.
        RuntimeError: If the API request fails or returns no usable answer.
    """
    if not API_KEY:
        raise ValueError("NVIDIA_API_KEY is missing from .env")

    if not question or not question.strip():
        raise ValueError("Question cannot be empty")

    if not retrieved_docs:
        return "I don't know based on the provided context."

    context_parts = []

    for index, doc in enumerate(retrieved_docs, start=1):
        text = doc.get("text", "")
        if text and text.strip():
            source = doc.get("source", "")
            chunk_id = doc.get("chunk_id")
            page_label = _format_page_label(doc)
            label = f"[{index}]"
            if source:
                label += f" {source}"
            if page_label:
                label += f", {page_label}"
            if chunk_id is not None:
                label += f", chunk {chunk_id}"
            context_parts.append(f"{label}: {text.strip()}")

    if not context_parts:
        return "I don't know based on the provided context."

    context = "\n".join(
        f"{i}. {text}" for i, text in enumerate(context_parts, start=1)
    )

    messages = [
        {
            "role": "system",
            "content": (
                "Answer using only the supplied document context. "
                "You may use the prior conversation history to understand "
                "follow-up references, but do not use outside knowledge or "
                "invent facts. If the context is insufficient, reply exactly: "
                "I don't know based on the provided document. "
                "Give a concise answer and cite supporting context "
                "with its bracket number, such as [1], and include the "
                "page number when provided (e.g., [1] (Page 3))."
            ),
        }
    ]

    if chat_history:
        for turn in chat_history:
            role = turn.get("role")
            content = (turn.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})

    messages.append(
        {
            "role": "user",
            "content": (
                f"Document context:\n{context}\n\n"
                f"Question: {question}\n"
                "Answer:"
            ),
        }
    )

    return _post_chat_completion(
        messages,
        max_tokens=max_tokens,
        max_retries=max_retries,
    )


if __name__ == "__main__":
    test_question = (
        "Which magazine was started first Arthur's Magazine "
        "or First for Women?"
    )

    test_docs = [
        {
            "text": (
                "Arthur's Magazine was an American literary periodical "
                "published from 1844 to 1846."
            )
        },
        {
            "text": (
                "First for Women is an American women's magazine "
                "first published in 1989."
            )
        },
    ]

    try:
        answer = generate_answer(test_question, test_docs)
        print("Question:", test_question)
        print("Answer:", answer)
    except (ValueError, RuntimeError) as exc:
        print("Error:", exc)
