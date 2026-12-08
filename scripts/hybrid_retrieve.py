import json
import logging
import os
import requests
import argparse
import time
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


load_dotenv()


# ---------------- Configuration ----------------

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv(
    "PINECONE_UPLOAD_INDEX_NAME",
    "user-documents",
)

MODEL = os.getenv(
    "NVIDIA_EMBEDDING_MODEL",
    "nvidia/nemotron-3.5-embed-1b",
)
EMBEDDING_URL = "https://integrate.api.nvidia.com/v1/embeddings"

BASE_DIR = Path(__file__).resolve().parent.parent
CHUNKS_DIR = BASE_DIR / "data" / "user_uploads" / "chunks"

TOP_K = 10
CANDIDATE_K = 50
RRF_K = 60

RERANKER_MODEL = "nvidia/nemotron-3.5-rerank-8b"
RERANKER_URL = (
    "https://ai.api.nvidia.com/v1/retrieval/"
    "nvidia/nemotron-3.5-rerank-8b/reranking"
)


# ---------------- Load Reranker Configuration ----------------

# ---------------- Load Local Corpus ----------------

def _normalize_page_no(value):
    """Normalize a page number metadata value to int or None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalize_page_numbers(values, fallback_page_no=None):
    """Normalize a collection of page numbers to a sorted unique list of ints."""
    if values:
        normalized = set()
        for value in values:
            page = _normalize_page_no(value)
            if page is not None:
                normalized.add(page)
        if normalized:
            return sorted(normalized)
    return [fallback_page_no] if fallback_page_no is not None else []


def load_contexts(document_id=None):
    """Load chunk records produced for one uploaded document."""
    if document_id:
        context_files = [CHUNKS_DIR / f"{document_id}.jsonl"]
        if not context_files[0].exists():
            raise FileNotFoundError(
                f"Chunk file not found: {context_files[0]}"
            )
    else:
        context_files = sorted(CHUNKS_DIR.glob("*.jsonl"))
        if not context_files:
            raise FileNotFoundError("No uploaded document chunks found")

    records = []
    for context_file in context_files:
        with context_file.open("r", encoding="utf-8") as file:
            for line in file:
                if line.strip():
                    record = json.loads(line)
                    metadata = record.get("metadata", {})
                    page_no = _normalize_page_no(metadata.get("page_no"))
                    page_numbers = _normalize_page_numbers(
                        metadata.get("page_numbers"),
                        page_no,
                    )
                    if page_no is None and page_numbers:
                        page_no = page_numbers[0]
                    records.append({
                        "id": str(record["id"]),
                        "document_id": str(
                            metadata.get("document_id", context_file.stem)
                        ),
                        "source": str(metadata.get("source", "")),
                        "chunk_id": metadata.get("chunk_id"),
                        "page_no": page_no,
                        "page_numbers": page_numbers,
                        "text": record["text"],
                    })

    if not records:
        raise ValueError("No context sentences found.")

    return records


# ---------------- Tokenization ----------------

def tokenize(text):
    """
    Tokenize text for BM25 keyword retrieval.

    Args:
        text (str): Input text.

    Returns:
        list: Lowercase tokens.
    """

    return text.lower().split()


# ---------------- NVIDIA Query Embedding ----------------

def embed_query(question):
    """
    Generate a query embedding using NVIDIA.

    Args:
        question (str): User's question.

    Returns:
        list: Query embedding vector.
    """

    if not NVIDIA_API_KEY:
        raise ValueError(
            "NVIDIA_API_KEY is missing from .env"
        )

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

    vector = response.json()["data"][0]["embedding"]

    if len(vector) != 2048:
        raise ValueError(
            f"Expected 2048 dimensions, got {len(vector)}"
        )

    return vector


# ---------------- Dense Retrieval ----------------

def dense_search(question, top_k=CANDIDATE_K, document_id=None):
    """
    Retrieve candidate sentences from Pinecone.

    Args:
        question (str): User's question.
        top_k (int): Number of dense candidates.

    Returns:
        list: Dense retrieval results.
    """

    if not PINECONE_API_KEY:
        raise ValueError(
            "PINECONE_API_KEY is missing from .env"
        )

    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(INDEX_NAME)

    vector = embed_query(question)

    response = index.query(
        vector=vector,
        top_k=top_k,
        include_metadata=True,
        filter={"document_id": {"$eq": document_id}}
        if document_id
        else None,
    )

    results = []

    for match in response.matches:
        metadata = match.metadata or {}
        page_no = _normalize_page_no(metadata.get("page_no"))
        page_numbers = _normalize_page_numbers(
            metadata.get("page_numbers"),
            page_no,
        )
        if page_no is None and page_numbers:
            page_no = page_numbers[0]

        results.append({
            "id": str(match.id),
            "document_id": str(metadata.get("document_id", "")),
            "source": metadata.get("source", ""),
            "chunk_id": metadata.get("chunk_id"),
            "page_no": page_no,
            "page_numbers": page_numbers,
            "text": metadata.get("text", ""),
            "dense_score": float(match.score),
        })

    return results


# ---------------- BM25 Retrieval ----------------

def bm25_search(question, records, top_k=CANDIDATE_K):
    """
    Retrieve candidate sentences using BM25.

    Args:
        question (str): User's question.
        records (list): Local context records.
        top_k (int): Number of BM25 candidates.

    Returns:
        list: BM25 retrieval results.
    """

    tokenized_corpus = [
        tokenize(record["text"])
        for record in records
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    scores = bm25.get_scores(
        tokenize(question)
    )

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True,
    )

    results = []

    for i in ranked_indices:

        if len(results) >= top_k:
            break

        if scores[i] <= 0:
            break

        record = records[i]

        results.append({
            "id": str(record["id"]),
            "document_id": record.get("document_id", ""),
            "source": record.get("source", ""),
            "chunk_id": record.get("chunk_id"),
            "page_no": record.get("page_no"),
            "page_numbers": record.get("page_numbers", []),
            "text": record["text"],
            "bm25_score": float(scores[i]),
        })

    return results


# ---------------- Reciprocal Rank Fusion ----------------

def reciprocal_rank_fusion(
    dense_results,
    bm25_results,
    k=RRF_K,
):
    """
    Combine Dense and BM25 rankings using RRF.

    Args:
        dense_results (list): Dense retrieval results.
        bm25_results (list): BM25 retrieval results.
        k (int): RRF constant.

    Returns:
        list: Fused and ranked results.
    """

    fused = {}

    # Combine scores from both retrieval systems.
    for results in (dense_results, bm25_results):

        for rank, document in enumerate(results, start=1):

            doc_id = document["id"]

            if doc_id not in fused:
                fused[doc_id] = {
                    **document,
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "bm25_rank": None,
                }
            else:
                if fused[doc_id].get("page_no") is None and document.get("page_no") is not None:
                    fused[doc_id]["page_no"] = document["page_no"]
                if not fused[doc_id].get("page_numbers") and document.get("page_numbers"):
                    fused[doc_id]["page_numbers"] = document["page_numbers"]

            fused[doc_id]["rrf_score"] += (
                1 / (k + rank)
            )

    # Store Dense ranks.
    for rank, document in enumerate(
        dense_results,
        start=1,
    ):
        fused[document["id"]]["dense_rank"] = rank

    # Store BM25 ranks.
    for rank, document in enumerate(
        bm25_results,
        start=1,
    ):
        fused[document["id"]]["bm25_rank"] = rank

    return sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )


# ---------------- NVIDIA API Reranking ----------------

def rerank_results(
    question,
    candidates,
    top_k=TOP_K,
):
    """
    Rerank candidate sentences using NVIDIA's reranking API.

    Args:
        question (str): User's question.
        candidates (list): Candidate sentences from RRF.
        top_k (int): Number of final results.

    Returns:
        list: Reranked candidates.
    """

    if not candidates:
        return []

    if not NVIDIA_API_KEY:
        raise ValueError("NVIDIA_API_KEY is missing from .env")

    response = requests.post(
        RERANKER_URL,
        headers={
            "Authorization": f"Bearer {NVIDIA_API_KEY}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        json={
            "model": RERANKER_MODEL,
            "query": {"text": question},
            "passages": [
                {"text": document["text"]}
                for document in candidates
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

    reranked_results = []

    for item in rankings:
        index = item["index"]
        if not 0 <= index < len(candidates):
            raise ValueError(
                f"Reranker returned invalid passage index: {index}"
            )

        reranked_document = candidates[index].copy()
        reranked_document["reranker_score"] = float(item["logit"])
        reranked_results.append(
            reranked_document
        )

    # Sort by API relevance score.
    reranked_results.sort(
        key=lambda item: item["reranker_score"],
        reverse=True,
    )

    return reranked_results[:top_k]


# ---------------- Hybrid Retrieval ----------------

def hybrid_search(question, document_id=None, top_k=TOP_K):
    """
    Perform Dense + BM25 + RRF retrieval,
    followed by cross-encoder reranking.

    Args:
        question (str): User's question.
        top_k (int): Number of final results.

    Returns:
        list: Final reranked results.
    """

    search_started = time.perf_counter()
    # Load local corpus.
    records = load_contexts(document_id)
    logger.info(
        "Loaded retrieval corpus: document_id=%s records=%d duration_ms=%.1f",
        document_id or "all",
        len(records),
        (time.perf_counter() - search_started) * 1000,
    )

    # Stage 1: Dense retrieval.
    stage_started = time.perf_counter()
    dense_results = dense_search(
        question,
        document_id=document_id,
        top_k=CANDIDATE_K,
    )
    logger.info(
        "Dense retrieval completed: document_id=%s results=%d duration_ms=%.1f",
        document_id or "all",
        len(dense_results),
        (time.perf_counter() - stage_started) * 1000,
    )

    # Stage 2: BM25 retrieval.
    stage_started = time.perf_counter()
    bm25_results = bm25_search(
        question,
        records,
        top_k=CANDIDATE_K,
    )
    logger.info(
        "BM25 retrieval completed: document_id=%s results=%d duration_ms=%.1f",
        document_id or "all",
        len(bm25_results),
        (time.perf_counter() - stage_started) * 1000,
    )

    # Stage 3: Reciprocal Rank Fusion.
    fused_results = reciprocal_rank_fusion(
        dense_results,
        bm25_results,
    )
    logger.info(
        "Retrieval fusion completed: document_id=%s results=%d",
        document_id or "all",
        len(fused_results),
    )

    # Stage 4: Cross-encoder reranking.
    stage_started = time.perf_counter()
    reranked_results = rerank_results(
        question,
        fused_results,
        top_k=top_k,
    )
    logger.info(
        "Reranking completed: document_id=%s results=%d duration_ms=%.1f total_duration_ms=%.1f",
        document_id or "all",
        len(reranked_results),
        (time.perf_counter() - stage_started) * 1000,
        (time.perf_counter() - search_started) * 1000,
    )

    return reranked_results


# ---------------- Run Test ----------------

def main():
    """
    Run hybrid retrieval and print ranked sentences.
    """

    parser = argparse.ArgumentParser()
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--question")
    args = parser.parse_args()
    question = (args.question or input("Enter your question: ")).strip()

    if not question:
        print("Please enter a question.")
        return

    results = hybrid_search(question, args.document_id)

    print(f"\nQuestion: {question}")

    print(
        f"Hybrid retrieval + reranking returned "
        f"{len(results)} sentences\n"
    )

    for rank, doc in enumerate(
        results,
        start=1,
    ):

        print(
            f"Rank: {rank} | "
            f"Reranker Score: "
            f"{doc['reranker_score']:.5f} | "
            f"RRF Score: "
            f"{doc['rrf_score']:.5f} | "
            f"Dense Rank: "
            f"{doc['dense_rank']} | "
            f"BM25 Rank: "
            f"{doc['bm25_rank']}"
        )

        print(f"Source: {doc['source']}")
        if doc.get("page_no") is not None:
            print(f"Page: {doc['page_no']}")
        print(f"Chunk: {doc['chunk_id']}")

        print(f"Text: {doc['text']}")

        print("-" * 70)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    main()