# RAG-Based-QA-System

An end-to-end Retrieval-Augmented Generation (RAG) Question Answering system built with **Docling**, **NVIDIA Nemotron**, **Pinecone**, **BM25 + Reciprocal Rank Fusion (RRF)**, **FastAPI**, and **Streamlit**.

Upload documents in multiple formats, parse and chunk them with structure & page-number preservation, index dense embeddings into Pinecone, retrieve context via hybrid search + cross-encoder reranking, and ask multi-turn questions with grounded, citation-backed answers.

---

## Key Features

- **Structure-Aware Document Ingestion (Docling)**: Converts `.pdf`, `.docx`, `.pptx`, `.xlsx`, `.html`, `.htm`, `.md`, and `.txt` files (up to 20 MB) into Markdown and token-bounded semantic chunks (`HybridChunker`, max 400 tokens with `sentence-transformers/all-MiniLM-L6-v2`, `merge_peers=True`, `repeat_table_header=True`), preserving 1-based page provenance (`page_no`, `page_numbers`).
- **Two-Stage Hybrid Retrieval + Reranking**:
  - **Dense Search**: 2048-dimensional embeddings via `nvidia/nemotron-3.5-embed-1b` stored in Pinecone (`user-documents` serverless index, cosine similarity).
  - **Sparse Search**: Local lexical matching with `BM25Okapi` (`rank-bm25`).
  - **Fusion**: Reciprocal Rank Fusion (`RRF_K = 60`) combining top-50 dense and top-50 BM25 candidates.
  - **Cross-Encoder Reranking**: `nvidia/nemotron-3.5-rerank-8b` scores and selects the top-K passages.
- **Grounded Generation & Citations**: `nvidia/nemotron-3.5-bolt-e4b` answers strictly from retrieved passages with inline bracket and page citations (e.g., `[1] (Page 3)`), or declines when evidence is insufficient.
- **Multi-Turn Conversation Memory**: Thread-safe session memory (`ConversationMemoryStore`) and follow-up query rewriting (`contextualize_question`) across the QA service, FastAPI endpoints, and Streamlit UI.
- **Dual Interfaces**: Run standalone via **Streamlit Studio** (`Direct Service` mode) or decoupled over HTTP via the **FastAPI REST API**.

---

## Architecture

```text
[User Document: PDF / DOCX / PPTX / XLSX / HTML / MD / TXT]
                         │
                         ▼
             Docling DocumentConverter
             (Layout parsing & Markdown export)
                         │
                         ▼
             Docling HybridChunker (400 tokens max)
             (Structured JSONL chunks + page metadata)
                         │
                         ├────────────────────────────────┐
                         ▼                                ▼
           NVIDIA Nemotron-3.5-embed-1b            BM25Okapi Corpus
           (2048-d dense passage vectors)         (Local JSONL chunks)
                         │                                │
                         ▼                                │
           Pinecone Vector Index                          │
           (Index: user-documents)                        │
                         │                                │
─────────────────────────┼────────────────────────────────┼────────────────────
Query Execution:         │  (Optional: query contextualization via chat history)
                         ▼                                ▼
                   Dense Search                     BM25 Search
                (Top 50 candidates)              (Top 50 candidates)
                         │                                │
                         └───────────────┬────────────────┘
                                         ▼
                           Reciprocal Rank Fusion (RRF)
                             score += 1 / (60 + rank)
                                         │
                                         ▼
                           NVIDIA Nemotron-3.5-rerank-8b
                            (Cross-encoder top-K rerank)
                                         │
                                         ▼
                           NVIDIA Nemotron-3.5-bolt-e4b
                      (Grounded answer with [n] & page refs)
```

---

## Prerequisites & Installation

- **Python**: `>= 3.12` (see `.python-version`)
- **API Keys**:
  - [NVIDIA NIM / Integrate API key](https://build.nvidia.com/) (`NVIDIA_API_KEY`)
  - [Pinecone API key](https://www.pinecone.io/) (`PINECONE_API_KEY`)

### 1. Install Dependencies

Using **`uv`** (recommended):

```powershell
uv sync
```

Or using **`pip`**:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create a `.env` file in the repository root:

```env
NVIDIA_API_KEY=your_nvidia_api_key
PINECONE_API_KEY=your_pinecone_api_key

# Optional overrides (defaults shown)
PINECONE_UPLOAD_INDEX_NAME=user-documents
NVIDIA_EMBEDDING_MODEL=nvidia/nemotron-3.5-embed-1b
NVIDIA_CHAT_MODEL=nvidia/nemotron-3.5-bolt-e4b
```

> Note: `scripts/upload_to_pinecone.py` automatically creates the `user-documents` serverless index (`dimension=2048`, `metric="cosine"`, `cloud="aws"`, `region="us-east-1"`) if it does not already exist. The legacy `PINECONE_INDEX_NAME` (`context-data`) is only used by the offline HotpotQA script `scripts/retrieve.py`.

---

## Running the Streamlit UI

Launch **RAG Intelligence Studio** from the repository root:

```powershell
uv run streamlit run streamlit_app.py
```

*(or `streamlit run streamlit_app.py` inside an activated virtual environment)*

### UI Capabilities

- **Execution Mode Switcher**: Toggle in the sidebar between **Direct Service** (runs pipelines in-process) and **FastAPI REST API** (connects to `http://127.0.0.1:8000` by default).
- **Interactive Q&A**:
  - Scope queries across **all uploaded documents** or target a **single document**.
  - Attach one or more files directly in the chat bar, or use **Quick Upload** in the sidebar.
  - Tune **Top K** (`1–20`) and toggle **Conversation Memory** (`memory_turns` `1–12`, default `6`).
  - Inspect expandable evidence cards displaying source filenames, page numbers, chunk IDs, Reranker Logit / Dense scores, and chunk text.
- **Document Ingestion & Library**: Batch upload documents with live 5-step pipeline progress, view chunk counts, target documents for chat, or delete local document artifacts.
- **Document Inspector**: Preview Docling-extracted Markdown (formatted or raw source), search and filter JSONL chunk records, and inspect original file metadata.
- **System Architecture**: View live Pinecone index health and vector counts, configured models/credentials status, local storage counts, and the pipeline diagram.

---

## Running the FastAPI Backend

Start the API server from the repository root:

```powershell
uv run uvicorn app.main:app --reload
```

*(or `uvicorn app.main:app --reload`)*

Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs`.

### Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Service health check (`status: "running"`) |
| `POST` | `/upload` | Upload, parse, chunk, embed, and index a document (`multipart/form-data` `file`) |
| `POST` | `/documents/upload` | Alias for document upload and automatic indexing |
| `GET` | `/list_documents` | List stored uploaded documents (`document_id`, `filename`, `size_bytes`) |
| `POST` | `/ask_question` | Ask a question across all uploaded documents |
| `POST` | `/documents/{document_id}/ask` | Ask a question scoped strictly to one `document_id` |
| `DELETE` | `/remove_document/{document_id}` | Remove locally stored artifacts (original, Markdown, chunks, embeddings) |
| `GET` | `/memory/{session_id}` | Retrieve stored conversation turns for a session |
| `DELETE` | `/memory/{session_id}` | Clear stored conversation turns for a session |

Both upload endpoints automatically run embedding generation and Pinecone upsert, returning `pipeline.ready_for_questions: "true"` and local artifact paths. If embedding generation or Pinecone indexing fails, the endpoint returns HTTP `502`.

### Example Question Request

```http
POST /documents/{document_id}/ask
Content-Type: application/json
```

```json
{
  "question": "What are the main findings?",
  "top_k": 5,
  "max_tokens": 512,
  "session_id": "user-session-1",
  "memory_turns": 6
}
```

You can also pass an explicit `history` array (`[{"role": "user" | "assistant", "content": "..."}]`) instead of relying on `session_id` memory. Responses return the grounded `answer` along with `sources` containing `document_id`, `chunk_id`, `page_no`, `page_numbers`, `source`, `text`, and `reranker_score`.

---

## CLI Pipeline Scripts

After a document upload writes chunk JSONL records for a `<document-id>`, you can also run the indexing and retrieval stages manually from the CLI:

```powershell
uv run python scripts/generate_embeddings.py --document-id <document-id>
uv run python scripts/upload_to_pinecone.py --document-id <document-id>
uv run python scripts/hybrid_retrieve.py --document-id <document-id> --question "Your question"
```

Retrieval filters Pinecone queries by `document_id` when specified, ensuring one document cannot leak chunks from another.

---

## Testing & Offline Evaluation

### Unit Tests

Run the unit test suite (covers multi-turn conversation memory, page metadata propagation, FastAPI endpoints, and Streamlit UI rendering):

```powershell
uv run python -m unittest discover -s tests -v
```

### Offline HotpotQA Evaluation

Offline dataset prep and retrieval/QA benchmarks live under `scripts/data_prep/`, `scripts/evaluation/`, and `scripts/tests/`, with recorded outputs in `results/`:

- `results/retrieval_only_summary.json` (100 HotpotQA questions evaluated with Hybrid RRF, `top_k=10`):
  - **Recall@1**: `0.2795` | **Precision@1**: `0.6500`
  - **Recall@3**: `0.4897` | **Precision@3**: `0.3933`
  - **Recall@5**: `0.6300` | **Precision@5**: `0.3020`
  - **Recall@10**: `0.7815` | **Precision@10**: `0.1900`

---

## Project Structure

```text
RAG-Based-QA-System/
├── app/
│   ├── main.py                         # FastAPI entry point and health endpoint
│   ├── routes/
│   │   └── document_routes.py          # Upload, QA, document management, and memory routes
│   └── services/
│       ├── chunking.py                 # Chunk record creation (with page metadata) & JSONL persistence
│       ├── document_parser.py          # Docling DocumentConverter & HybridChunker wrapper
│       ├── document_storage.py         # Local document listing and artifact cleanup
│       ├── memory.py                   # Thread-safe ConversationMemoryStore
│       └── qa_service.py               # Query contextualization, hybrid retrieval, and answer generation
├── config/
│   └── settings.py                     # Shared environment settings
├── scripts/
│   ├── generate_embeddings.py          # Batch NVIDIA embedding generation for uploaded chunks
│   ├── upload_to_pinecone.py           # Validated Pinecone index creation and vector upsert
│   ├── hybrid_retrieve.py              # Dense + BM25 + RRF + NVIDIA cross-encoder reranking
│   ├── reranker.py                     # DocumentReranker helper class
│   ├── generate_answer.py              # Query rewriting & grounded NVIDIA chat completion
│   ├── retrieve.py                     # Legacy HotpotQA dense retrieval script
│   ├── data_prep/                      # HotpotQA dataset preparation (dataset.py)
│   ├── evaluation/                     # Offline retrieval & end-to-end QA benchmarks
│   └── tests/                          # Manual API, model, and chunk validation scripts
├── src/rag/
│   └── document_parser.py              # Standalone Docling parser module
├── tests/
│   ├── test_memory.py                  # Unit tests for conversation memory across QA, API, and UI
│   └── test_page_metadata.py           # Unit tests for page provenance across the pipeline
├── data/
│   ├── user_uploads/                   # original/, extracted_text/, chunks/, embeddings/
│   └── hotpotqa/                       # Offline HotpotQA dataset & evaluation artifacts
├── results/                            # Recorded evaluation summaries and outputs
├── streamlit_app.py                    # RAG Intelligence Studio web UI
├── pyproject.toml                      # Project metadata and uv dependencies
├── requirements.txt                    # Pip dependency list
└── uv.lock                             # Locked dependency graph
```
