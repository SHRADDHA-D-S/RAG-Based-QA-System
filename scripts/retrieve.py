
from cv2 import sort
import os
import requests
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()

# Configuration
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "context-data")

MODEL = os.getenv(
    "NVIDIA_EMBEDDING_MODEL",
    "nvidia/nemotron-3.5-embed-1b",
)
EMBEDDING_URL = "https://integrate.api.nvidia.com/v1/embeddings"
TOP_K = 10


def embed_query(question: str) -> list[float]:
    """Convert a question into a vector using NVIDIA embeddings."""

    if not NVIDIA_API_KEY:
        raise ValueError("NVIDIA_API_KEY is missing from .env")

    response = requests.post(
        EMBEDDING_URL,
        headers={
            "Authorization": f"Bearer {NVIDIA_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "input": [question],
            "model": MODEL,
            "input_type": "query",
            "encoding_format": "float",
        },
        timeout=60,
    )

    response.raise_for_status()
    data = response.json()["data"]
    embedding = data[0]["embedding"]

    if len(embedding) != 2048:
        raise ValueError(
            f"Expected 2048 dimensions, got {len(embedding)}"
        )

    return embedding


def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    """Retrieve the most relevant sentences from Pinecone."""

    if not PINECONE_API_KEY:
        raise ValueError("PINECONE_API_KEY is missing from .env")

    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(INDEX_NAME)

    query_vector = embed_query(question)

    result = index.query(
        vector=query_vector,
        top_k=top_k,
        include_metadata=True,
    )

    documents = []

    for rank, match in enumerate(result.matches, start=1):
        metadata = match.metadata or {}

        documents.append({
            "rank": rank,
            "context_id": match.id,
            "title_id": metadata.get("title_id"),
            "title": metadata.get("title"),
            "position": metadata.get("position"),
            "text": metadata.get("text"),
            "score": match.score,
        })

    return documents


def main():
    """Run a retrieval test and display the results."""

    question = input("Enter your question: ").strip()

    if not question:
        print("Please enter a question.")
        return

    documents = retrieve(question)

    if not documents:
        print("No matching sentences found.")
        return

    print(f"\nQuestion: {question}")
    print(f"Retrieved {len(documents)} sentences\n")

    for doc in documents:
        print(f"Rank: {doc['rank']} | Score: {doc['score']:.4f}")
        print(f"Title: {doc['title']}")
        print(
            f"Ground-truth key format: "
            f"({doc['title_id']}, {doc['position']})"
        )
        print(f"Text: {doc['text']}")
        print("-" * 70)


if __name__ == "__main__":
    main()



