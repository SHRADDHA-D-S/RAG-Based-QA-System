# RAG-Based-QA-System
An intelligent RAG-based Question Answering System that retrieves relevant information and generates accurate, context-aware responses using Large Language Models.

## Streamlit Studio Interface

Launch the interactive web UI for document ingestion, search, and neural QA:

```powershell
streamlit run streamlit_app.py
```
*(or using `uv run streamlit run streamlit_app.py`)*

The Streamlit UI provides:
- **Interactive Q&A & Chat**: Grounded answers with citation brackets (`[1]`, `[2]`), query across all uploaded documents or target an individual document, and adjustable `top_k`.
- **Evidence & Source Attribution**: Expandable cards showing Cross-Encoder Reranker scores, RRF ranks, chunk IDs, and source document snippets.
- **Document Ingestion & Management**: Upload `.pdf`, `.docx`, `.pptx`, `.xlsx`, `.html`, `.md`, or `.txt` files with live step-by-step pipeline tracking, and document deletion.
- **Deep Document Inspector**: View Docling-extracted Markdown (formatted or raw source) and search through structured chunk JSONL records.
- **System Diagnostics & Architecture**: Live Pinecone index health & vector statistics, active NVIDIA Nemotron models, and execution architecture flow.

## Upload API

The primary workflow is user document ingestion:

```text
Upload document
    -> Save original file
    -> Docling Markdown extraction
    -> Docling HybridChunker structured chunks
    -> JSONL chunk persistence
```

Start the API from the repository root:

```powershell
uvicorn app.main:app --reload
```

The upload endpoint is `POST /documents/upload`.

The public API also exposes:

- `POST /upload` with a multipart `file` field
- `GET /list_documents`
- `POST /ask_question` with `question` and optional `top_k`, searching all uploaded documents
- `DELETE /remove_document/{document_id}`

Ask questions about an uploaded document with:

```text
POST /documents/{document_id}/ask
Content-Type: application/json
```

```json
{
  "question": "What is this document about?",
  "top_k": 5
}
```

The response contains a grounded `answer` and the retrieved `sources`.

After an upload returns a `document_id`, process that document's chunks:

```powershell
python scripts/generate_embeddings.py --document-id <document-id>
python scripts/upload_to_pinecone.py --document-id <document-id>
python scripts/hybrid_retrieve.py --document-id <document-id> --question "Your question"
```

Retrieval is filtered by `document_id`, so one uploaded document cannot return
chunks from another document.

Uploaded-document vectors use the dedicated Pinecone index
`user-documents` by default. Override it with:

```env
PINECONE_UPLOAD_INDEX_NAME=user-documents
```

The older HotpotQA index is not used by the user-upload workflow.

Both upload endpoints run the full indexing pipeline automatically:

1. Generate embeddings for the document chunks.
2. Upload embeddings to the configured Pinecone index.
3. Return `pipeline.ready_for_questions: true`.

The upload fails with HTTP `502` if embedding generation or Pinecone indexing fails.

## Script organization

- `scripts/` contains reusable embedding, retrieval, reranking, and answer-generation pipeline code.
- `scripts/evaluation/` contains offline HotpotQA evaluation scripts.
- `scripts/tests/` contains manual API/model checks and chunk validation.
- `scripts/data_prep/` contains offline dataset preparation.
