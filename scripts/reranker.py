import os

import requests
from dotenv import load_dotenv


load_dotenv()


RERANKER_MODEL = "nvidia/nemotron-3.5-rerank-8b"
RERANKER_URL = (
    "https://ai.api.nvidia.com/v1/retrieval/"
    "nvidia/nemotron-3.5-rerank-8b/reranking"
)


class DocumentReranker:
    """
    Rerank retrieved documents based on their relevance
    to a user query.
    """

    def __init__(
        self,
        model_name: str = RERANKER_MODEL,
    ):
        self.model_name = model_name
        self.api_key = os.getenv("NVIDIA_API_KEY")

    def rerank(
        self,
        query: str,
        documents: list[dict],
        top_k: int = 5,
    ) -> list[dict]:
        """
        Rerank documents and return the top K results.

        Each document should contain a 'text' field.
        """

        if not documents:
            return []

        if not self.api_key:
            raise ValueError("NVIDIA_API_KEY is missing from .env")

        response = requests.post(
            RERANKER_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            json={
                "model": self.model_name,
                "query": {"text": query},
                "passages": [
                    {"text": document["text"]}
                    for document in documents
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

        ranked_documents = []

        for item in rankings:
            index = item["index"]
            if not 0 <= index < len(documents):
                raise ValueError(
                    f"Reranker returned invalid passage index: {index}"
                )

            result = documents[index].copy()
            result["reranker_score"] = float(item["logit"])
            ranked_documents.append(result)

        ranked_documents.sort(
            key=lambda item: item["reranker_score"],
            reverse=True,
        )

        return ranked_documents[:top_k]