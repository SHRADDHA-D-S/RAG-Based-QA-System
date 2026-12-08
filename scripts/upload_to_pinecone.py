
import json
import logging
import math
import os
import time
import argparse
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

logger = logging.getLogger(__name__)


# -------------------- Configuration --------------------

load_dotenv()

API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv(
    "PINECONE_UPLOAD_INDEX_NAME",
    "user-documents",
)

DIMENSION = 2048
METRIC = "cosine"
CLOUD = "aws"
REGION = "us-east-1"

BATCH_SIZE = 100
BASE_DIR = Path(__file__).resolve().parent.parent
EMBEDDINGS_DIR = BASE_DIR / "data" / "user_uploads" / "embeddings"

REQUIRED_METADATA = {"document_id", "source", "chunk_id", "text"}


# -------------------- Validate Configuration --------------------

if not API_KEY:
    raise ValueError(
        "PINECONE_API_KEY is missing. Add it to your .env file."
    )

# -------------------- Initialize Pinecone --------------------

pc = Pinecone(api_key=API_KEY)


def create_or_get_index():
    """Create the Pinecone index if needed and return the index."""

    index_names = pc.list_indexes().names()

    if INDEX_NAME not in index_names:
        logger.info("Creating Pinecone index: index=%s", INDEX_NAME)

        pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric=METRIC,
            spec=ServerlessSpec(
                cloud=CLOUD,
                region=REGION,
            ),
        )

        # Wait until the index is ready.
        logger.info("Waiting for Pinecone index readiness: index=%s", INDEX_NAME)
        while True:
            description = pc.describe_index(INDEX_NAME)

            if description.status["ready"]:
                break

            time.sleep(2)

        logger.info("Pinecone index created: index=%s", INDEX_NAME)

    else:
        logger.info("Pinecone index already exists: index=%s", INDEX_NAME)

    description = pc.describe_index(INDEX_NAME)

    if description.dimension != DIMENSION:
        raise ValueError(
            f"Dimension mismatch! Index dimension: "
            f"{description.dimension}, expected: {DIMENSION}."
        )

    if description.metric != METRIC:
        raise ValueError(
            f"Metric mismatch! Index metric: {description.metric}, "
            f"expected: {METRIC}."
        )

    return pc.Index(INDEX_NAME)


# -------------------- Read and Validate Data --------------------

def read_embedding_batches(file_path, batch_size):
    """Read JSONL embeddings and yield validated batches."""

    batch = []
    seen_ids = set()
    total_records = 0

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                ) from exc

            vector_id = record.get("id")
            values = record.get("values")
            metadata = record.get("metadata")

            if not isinstance(vector_id, str) or not vector_id:
                raise ValueError(
                    f"Missing or invalid ID on line {line_number}"
                )

            if vector_id in seen_ids:
                raise ValueError(
                    f"Duplicate vector ID on line {line_number}: "
                    f"{vector_id}"
                )

            if not isinstance(values, list) or len(values) != DIMENSION:
                raise ValueError(
                    f"Expected {DIMENSION} vector values on line "
                    f"{line_number}"
                )

            if not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                for value in values
            ):
                raise ValueError(
                    f"Invalid vector values on line {line_number}"
                )

            if not isinstance(metadata, dict):
                raise ValueError(
                    f"Invalid metadata on line {line_number}"
                )

            missing = REQUIRED_METADATA - metadata.keys()

            if missing:
                raise ValueError(
                    f"Missing metadata fields on line {line_number}: "
                    f"{sorted(missing)}"
                )

            if not isinstance(metadata["chunk_id"], int):
                raise ValueError(
                    f"Invalid chunk_id on line {line_number}"
                )

            if "page_no" in metadata and metadata["page_no"] is not None:
                if (
                    not isinstance(metadata["page_no"], int)
                    or isinstance(metadata["page_no"], bool)
                ):
                    raise ValueError(
                        f"Invalid page_no on line {line_number}"
                    )

            if not isinstance(metadata["text"], str):
                raise ValueError(
                    f"Invalid text on line {line_number}"
                )

            seen_ids.add(vector_id)

            batch.append({
                "id": vector_id,
                "values": [float(value) for value in values],
                "metadata": metadata,
            })

            total_records += 1

            if len(batch) >= batch_size:
                yield batch
                batch = []

    if batch:
        yield batch

    if total_records == 0:
        raise ValueError("No embedding records found in the input file.")


# -------------------- Upload Embeddings --------------------

def main(document_id):
    """Create the index and upload sentence embeddings."""
    embeddings_file = EMBEDDINGS_DIR / f"{document_id}.jsonl"
    if not embeddings_file.exists():
        raise FileNotFoundError(f"Embeddings file not found: {embeddings_file}")

    logger.info(
        "Starting Pinecone upload: document_id=%s index=%s",
        document_id,
        INDEX_NAME,
    )
    index = create_or_get_index()

    total_uploaded = 0

    for batch_number, batch in enumerate(
        read_embedding_batches(embeddings_file, BATCH_SIZE),
        start=1,
    ):
        response = index.upsert(vectors=batch)

        total_uploaded += len(batch)
        logger.info(
            "Pinecone upload batch completed: document_id=%s batch=%d vectors=%d total=%d",
            document_id,
            batch_number,
            len(batch),
            total_uploaded,
        )

    stats = index.describe_index_stats()
    logger.info(
        "Pinecone upload completed: document_id=%s index=%s submitted=%d index_vectors=%d",
        document_id,
        INDEX_NAME,
        total_uploaded,
        stats.total_vector_count,
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Upload one uploaded document's embeddings to Pinecone."
    )
    parser.add_argument("--document-id", required=True)
    main(parser.parse_args().document_id)
