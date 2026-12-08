
import json
import logging
import os
import time
import argparse
from pathlib import Path

import requests
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------
load_dotenv()

API_KEY = os.getenv("NVIDIA_API_KEY")
MODEL = os.getenv(
    "NVIDIA_EMBEDDING_MODEL",
    "nvidia/nemotron-3.5-embed-1b",
)
API_URL = "https://integrate.api.nvidia.com/v1/embeddings"

BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_DIR = BASE_DIR / "data" / "user_uploads" / "chunks"
EMBEDDINGS_DIR = BASE_DIR / "data" / "user_uploads" / "embeddings"

BATCH_SIZE = 16
MAX_RETRIES = 3
REQUEST_TIMEOUT = 90


# --------------------------------------------------
# 2. Load sentence records
# --------------------------------------------------
def load_chunks(file_path: Path) -> list[dict]:
    """Load and validate chunk records produced by the upload API."""
    records = []

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}") from error

            text = record.get("text", "").strip()
            metadata = record.get("metadata")
            if not record.get("id") or not text or not isinstance(metadata, dict):
                raise ValueError(f"Invalid chunk record on line {line_number}")

            records.append({
                "id": str(record["id"]),
                "text": text,
                "metadata": metadata,
            })

    return records


# --------------------------------------------------
# 3. Generate embeddings
# --------------------------------------------------
def embed_batch(texts, input_type="passage"):
    """Generate embeddings for a batch with retry handling."""
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    payload = {
        "input": texts,
        "model": MODEL,
        "input_type": input_type,
        "encoding_format": "float",
    }

    for attempt in range(MAX_RETRIES):
        try:
            response = requests.post(
                API_URL,
                headers=headers,
                json=payload,
                timeout=REQUEST_TIMEOUT,
            )

            # Retry rate limits and temporary server errors.
            if response.status_code == 429 or response.status_code >= 500:
                if attempt < MAX_RETRIES - 1:
                    time.sleep(2 ** attempt)
                    continue

            if not response.ok:
                raise RuntimeError(
                    f"NVIDIA API error {response.status_code}: "
                    f"{response.text[:1000]}"
                )

            result = response.json()
            data = result["data"]
            data.sort(key=lambda item: item["index"])

            vectors = [item["embedding"] for item in data]

            if len(vectors) != len(texts):
                raise ValueError(
                    f"Expected {len(texts)} embeddings, "
                    f"received {len(vectors)}."
                )

            dimensions = {len(vector) for vector in vectors}

            if len(dimensions) != 1:
                raise ValueError(
                    "Embedding dimensions differ within the batch."
                )

            return vectors

        except (requests.Timeout, requests.ConnectionError):
            if attempt == MAX_RETRIES - 1:
                raise

            time.sleep(2 ** attempt)

    raise RuntimeError("Embedding request failed after retries.")


# --------------------------------------------------
# 4. Generate and save JSONL
# --------------------------------------------------
def main(document_id: str) -> None:
    """Embed chunks for one uploaded document and save vectors."""
    if not API_KEY:
        raise RuntimeError(
            "NVIDIA_API_KEY is missing. Check your .env file."
        )

    input_file = CHUNKS_DIR / f"{document_id}.jsonl"
    output_file = EMBEDDINGS_DIR / f"{document_id}.jsonl"

    if not input_file.exists():
        raise FileNotFoundError(f"Chunk file not found: {input_file}")

    records = load_chunks(input_file)

    if not records:
        raise ValueError("No valid sentence records found.")

    total_batches = (len(records) + BATCH_SIZE - 1) // BATCH_SIZE
    logger.info(
        "Starting embedding generation: document_id=%s chunks=%d batches=%d model=%s",
        document_id,
        len(records),
        total_batches,
        MODEL,
    )

    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Write to a temporary file; replace final output only on success.
    temp_file = output_file.with_suffix(".tmp")
    vector_dimension = None
    records_written = 0

    try:
        with temp_file.open("w", encoding="utf-8") as output:
            for batch_number, start in enumerate(
                range(0, len(records), BATCH_SIZE),
                start=1,
            ):
                batch = records[start:start + BATCH_SIZE]
                texts = [record["text"] for record in batch]

                vectors = embed_batch(texts, input_type="passage")

                for record, vector in zip(batch, vectors):
                    if vector_dimension is None:
                        vector_dimension = len(vector)
                    elif len(vector) != vector_dimension:
                        raise ValueError(
                            "Embedding dimension changed between batches."
                        )

                    chunk_meta = record["metadata"]
                    item_metadata = {
                        "document_id": chunk_meta.get("document_id", ""),
                        "source": chunk_meta.get("source", ""),
                        "chunk_id": chunk_meta.get("chunk_id"),
                        "text": record["text"],
                    }
                    if chunk_meta.get("page_no") is not None and not isinstance(
                        chunk_meta.get("page_no"), bool
                    ):
                        item_metadata["page_no"] = int(chunk_meta["page_no"])
                    if chunk_meta.get("page_numbers"):
                        item_metadata["page_numbers"] = [
                            str(p) for p in chunk_meta["page_numbers"]
                        ]

                    item = {
                        "id": record["id"],
                        "values": vector,
                        "metadata": item_metadata,
                    }

                    output.write(
                        json.dumps(item, ensure_ascii=False) + "\n"
                    )
                    records_written += 1
                logger.info(
                    "Embedding batch completed: document_id=%s batch=%d/%d records=%d",
                    document_id,
                    batch_number,
                    total_batches,
                    len(batch),
                )

        temp_file.replace(output_file)

    except Exception:
        if temp_file.exists():
            temp_file.unlink()
        raise

    logger.info(
        "Embedding generation completed: document_id=%s records=%d dimensions=%s",
        document_id,
        records_written,
        vector_dimension,
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Generate embeddings for an uploaded document."
    )
    parser.add_argument("--document-id", required=True)
    main(parser.parse_args().document_id)
