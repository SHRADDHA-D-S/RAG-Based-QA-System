
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "data" / "hotpotqa" / "qa_data.json"
OUTPUT_DIR = PROJECT_ROOT / "results"
OUTPUT_FILE = OUTPUT_DIR / "answer_generation_test.json"

from scripts.hybrid_retrieve import hybrid_search


# --------------------------------------------------
# Configuration
# --------------------------------------------------

load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("NVIDIA_API_KEY")
MODEL = os.getenv("NVIDIA_CHAT_MODEL", "nvidia/nemotron-3.5-bolt-e4b")
BASE_URL = "https://integrate.api.nvidia.com/v1"

NUM_QUESTIONS = 5
TOP_K = 10
MAX_TOKENS = 500


# --------------------------------------------------
# Load QA dataset
# --------------------------------------------------

def load_questions(file_path):
    """Load QA examples stored as a list or ID-keyed dictionary."""

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        questions = data

    elif isinstance(data, dict):
        questions = []

        for question_id, item in data.items():
            if not isinstance(item, dict):
                continue

            example = item.copy()
            example.setdefault("id", question_id)
            questions.append(example)

    else:
        raise ValueError(
            f"Unsupported dataset format: {type(data).__name__}"
        )

    # Keep only records that contain a question.
    questions = [
        item for item in questions
        if isinstance(item.get("question"), str)
        and item["question"].strip()
    ]

    if not questions:
        raise ValueError(
            "No usable questions found. Check the question field "
            "inside qa_data.json."
        )

    print(f"Loaded {len(questions)} QA examples.")
    print("Available fields:", list(questions[0].keys()))

    return questions


# --------------------------------------------------
# Normalize retrieved documents
# --------------------------------------------------

def get_value(item, *keys, default=None):
    """Get the first available field from a dictionary."""

    if isinstance(item, dict):
        for key in keys:
            if item.get(key) is not None:
                return item[key]

    return default


def format_retrieved_documents(retrieved):
    """Convert common retrieval result formats into context text."""

    if retrieved is None:
        return "", []

    if isinstance(retrieved, dict):
        retrieved = (
            retrieved.get("results")
            or retrieved.get("documents")
            or retrieved.get("matches")
            or []
        )

    if not isinstance(retrieved, (list, tuple)):
        retrieved = [retrieved]

    context_parts = []
    document_ids = []

    for rank, item in enumerate(retrieved, start=1):
        if isinstance(item, tuple):
            # Support common (document, score) return values.
            item = item[0] if item else None

        if item is None:
            continue

        if isinstance(item, str):
            text = item
            doc_id = None

        elif isinstance(item, dict):
            text = get_value(
                item,
                "text",
                "page_content",
                "content",
                "chunk_text",
                "context",
                default=""
            )

            metadata = item.get("metadata", {})
            if not isinstance(metadata, dict):
                metadata = {}

            doc_id = get_value(
                item,
                "id",
                "document_id",
                "doc_id",
                "chunk_id",
                default=metadata.get("id")
            )

            if not text:
                text = metadata.get("text", "")

        else:
            # Support LangChain Document-like objects.
            text = getattr(item, "page_content", "")
            metadata = getattr(item, "metadata", {}) or {}
            doc_id = metadata.get("id") or metadata.get("document_id")

        if not text:
            continue

        context_parts.append(f"[Document {rank}]\n{text}")

        if doc_id is not None:
            document_ids.append(str(doc_id))

    return "\n\n".join(context_parts), document_ids


# --------------------------------------------------
# Generate answer with NVIDIA API
# --------------------------------------------------

def generate_answer(client, question, context):
    """Generate an answer using only the retrieved context."""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the question using the provided context. "
                    "Give a short, direct answer. Do not invent facts. "
                    "If the context does not contain enough information, "
                    "say that the answer cannot be determined from "
                    "the provided context."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Context:\n{context}\n\n"
                    f"Question: {question}\n\n"
                    "Answer:"
                ),
            },
        ],
        max_tokens=MAX_TOKENS,
        temperature=0.0,
    )

    # Standard OpenAI-compatible response.
    choice = response.choices[0] if response.choices else None

    if choice is None or choice.message is None:
        raise ValueError("The API returned no response choice.")

    content = choice.message.content

    # Some models may return content as a list of text blocks.
    if isinstance(content, list):
        text_parts = []

        for block in content:
            if isinstance(block, dict):
                text = block.get("text", "")
            else:
                text = getattr(block, "text", "")
            if text:
                text_parts.append(text)

        content = "\n".join(text_parts)

    if not isinstance(content, str) or not content.strip():
        finish_reason = getattr(choice, "finish_reason", None)
        raise ValueError(
            f"The model returned empty answer content. "
            f"Finish reason: {finish_reason}"
        )

    return content.strip()


# --------------------------------------------------
# Save progress after every question
# --------------------------------------------------

def save_results(results):
    """Save partial results so completed work is not lost."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)


# --------------------------------------------------
# Main evaluation
# --------------------------------------------------

def main():
    if not API_KEY:
        raise ValueError(
            "NVIDIA_API_KEY is missing. Check your project's .env file."
        )

    client = OpenAI(
        api_key=API_KEY,
        base_url=BASE_URL,
        timeout=90.0,
        max_retries=2,
    )

    questions = load_questions(DATA_FILE)[:NUM_QUESTIONS]

    results = []

    for index, example in enumerate(questions, start=1):
        question_id = example.get("id", str(index))
        question = example["question"].strip()

        actual_answer = get_value(
            example,
            "answer",
            "actual_answer",
            "gold_answer",
            default=""
        )

        print(f"\n{'=' * 60}")
        print(f"Question {index}/{len(questions)}")
        # print(f"ID: {question_id}")
        print(f"Question: {question}")

        result = {
            "id": question_id,
            "question": question,
            "actual_answer": actual_answer,
            "retrieved_document_ids": [],
            "retrieved_context": "",
            "agent_answer": "",
            "status": "started",
            "error": None,
        }

        try:
            # print("Retrieving documents...")

            retrieved = hybrid_search(question, top_k=TOP_K)

            context, document_ids = format_retrieved_documents(
                retrieved
            )

            result["retrieved_document_ids"] = document_ids
            result["retrieved_context"] = context

            if not context.strip():
                raise ValueError(
                    "Hybrid retrieval returned no usable text. "
                    "Check the return format of hybrid_search() "
                    "in scripts/hybrid_retrieve.py."
                )

            # print(f"Retrieved context length: {len(context)} characters")
            # print("Generating answer with NVIDIA...")

            answer = generate_answer(client, question, context)

            result["agent_answer"] = answer
            result["status"] = "success"

            print(f"Actual answer: {actual_answer}")
            print(f"Generated answer: {answer}")

        except Exception as exc:
            result["status"] = "failed"
            result["error"] = f"{type(exc).__name__}: {exc}"

            print(f"Error: {result['error']}")

        results.append(result)
        save_results(results)

        print(f"Saved progress to: {OUTPUT_FILE}")

        # Small pause between requests.
        if index < len(questions):
            time.sleep(1)

    successful = sum(
        result["status"] == "success" for result in results
    )
    failed = len(results) - successful

    print("\n" + "=" * 60)
    print("ANSWER GENERATION TEST COMPLETED")
    print(f"Questions processed: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    # print(f"Results file: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
