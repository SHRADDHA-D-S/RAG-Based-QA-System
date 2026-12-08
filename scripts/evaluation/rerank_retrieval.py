
import os
import requests
from dotenv import load_dotenv

from scripts.hybrid_retrieve import dense_search

load_dotenv()

API_KEY = os.getenv("NVIDIA_API_KEY")

RERANK_URL = (
    "https://ai.api.nvidia.com/v1/retrieval/"
    "nvidia/nemotron-3.5-rerank-8b/reranking"
)

RERANK_MODEL = "nvidia/nemotron-3.5-rerank-8b"

CANDIDATE_K = 20
FINAL_K = 10


def rerank_documents(question, documents):
    """Rerank retrieved sentences by relevance to the question."""

    if not API_KEY:
        raise ValueError("NVIDIA_API_KEY is missing from .env")

    if not documents:
        return []

    response = requests.post(
        RERANK_URL,
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        json={
            "model": RERANK_MODEL,
            "query": {"text": question},
            "passages": [
                {"text": doc["text"]}
                for doc in documents
            ],
            "truncate": "END",
        },
        timeout=120,
    )

    if response.status_code == 402:
        raise RuntimeError(
            "NVIDIA reranking API returned 402. "
            "Check model access, endpoint availability, and billing."
        )

    response.raise_for_status()
    rankings = response.json().get("rankings", [])

    reranked = []

    for item in rankings:
        index = item["index"]

        if not 0 <= index < len(documents):
            raise ValueError(
                f"Reranker returned invalid passage index: {index}"
            )

        document = documents[index].copy()
        document["rerank_score"] = item["logit"]
        reranked.append(document)

    return reranked


def main():
    """Retrieve candidates, rerank them, and print the top results."""

    question = input("Enter your question: ").strip()

    if not question:
        print("Please enter a question.")
        return

    # Step 1: Retrieve candidates using the existing dense retriever.
    candidates = dense_search(question, top_k=CANDIDATE_K)

    # Step 2: Rerank candidates.
    results = rerank_documents(question, candidates)

    # Step 3: Display the final top results.
    results = results[:FINAL_K]

    print(f"\nQuestion: {question}")
    print(f"Reranked results: {len(results)}\n")

    for rank, doc in enumerate(results, start=1):
        print(
            f"Rank: {rank} | "
            f"Rerank score: {doc['rerank_score']:.4f}"
        )
        print(f"Title: {doc['title']}")
        print(
            f"Supporting key: "
            f"({doc['title_id']}, {doc['position']})"
        )
        print(f"Text: {doc['text']}")
        print("-" * 70)


if __name__ == "__main__":
    main()
