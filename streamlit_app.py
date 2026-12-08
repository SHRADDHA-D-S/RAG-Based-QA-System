"""
RAG Intelligence Studio - Streamlit Application
A modern, production-grade interface for Document Parsing, Hybrid Retrieval,
Cross-Encoder Reranking, and Grounded Question Answering.
"""

import json
import logging
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Tuple

import requests
import streamlit as st
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("streamlit_app")

# Base directory
BASE_DIR = Path(__file__).resolve().parent
ORIGINAL_DOCS_DIR = BASE_DIR / "data" / "user_uploads" / "original"
EXTRACTED_TEXT_DIR = BASE_DIR / "data" / "user_uploads" / "extracted_text"
CHUNKS_DIR = BASE_DIR / "data" / "user_uploads" / "chunks"
EMBEDDINGS_DIR = BASE_DIR / "data" / "user_uploads" / "embeddings"

SUPPORTED_FILE_TYPES = [
    "pdf",
    "docx",
    "pptx",
    "xlsx",
    "html",
    "htm",
    "md",
    "txt",
]
ALLOWED_EXTENSIONS = {f".{ext}" for ext in SUPPORTED_FILE_TYPES}
MAX_UPLOAD_SIZE_MB = 20

# ==============================================================================
# 1. PAGE CONFIGURATION & STYLING
# ==============================================================================

st.set_page_config(
    page_title="RAG Intelligence Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for high-quality, distinctive styling
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    code, pre, .mono-text {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Top Banner / Hero Header */
    .hero-container {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.9) 0%, rgba(15, 23, 42, 0.95) 100%);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 14px;
        padding: 24px 28px;
        margin-bottom: 24px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.25);
    }

    .hero-title {
        font-size: 26px;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0;
        background: linear-gradient(90deg, #38bdf8, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-subtitle {
        font-size: 14px;
        color: #94a3b8;
        margin-top: 6px;
        margin-bottom: 14px;
    }

    /* Status Pills */
    .pill-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 12px;
        font-weight: 500;
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        color: #e2e8f0;
        margin-right: 8px;
        margin-bottom: 6px;
    }

    .pill-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #10b981;
    }

    .pill-dot.warning {
        background-color: #f59e0b;
    }

    /* Metric Card */
    .metric-card {
        background: rgba(30, 41, 59, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 14px 18px;
        text-align: left;
    }
    .metric-num {
        font-size: 22px;
        font-weight: 700;
        color: #f8fafc;
    }
    .metric-label {
        font-size: 12px;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Source Citation Card */
    .source-card {
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(56, 189, 248, 0.2);
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 12px;
        border-left: 3px solid #38bdf8;
    }
    .source-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 6px;
        font-size: 12px;
    }
    .source-title {
        font-weight: 600;
        color: #38bdf8;
    }
    .source-score {
        background: rgba(56, 189, 248, 0.15);
        color: #38bdf8;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 11px;
        font-weight: 600;
    }
    .source-text {
        font-size: 13px;
        line-height: 1.5;
        color: #cbd5e1;
    }

    /* Document Item */
    .doc-item-box {
        background: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 8px;
    }

    /* Step indicator */
    .step-badge {
        font-size: 11px;
        padding: 2px 8px;
        border-radius: 6px;
        background: rgba(99, 102, 241, 0.2);
        color: #a5b4fc;
        font-weight: 600;
        display: inline-block;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 2. SESSION STATE MANAGEMENT
# ==============================================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "qa_session_id" not in st.session_state:
    st.session_state.qa_session_id = str(uuid.uuid4())

if "enable_memory" not in st.session_state:
    st.session_state.enable_memory = True

if "memory_turns" not in st.session_state:
    st.session_state.memory_turns = 6

if "selected_document_id" not in st.session_state:
    st.session_state.selected_document_id = None

if "backend_mode" not in st.session_state:
    st.session_state.backend_mode = "Direct Service"

if "api_url" not in st.session_state:
    st.session_state.api_url = "http://127.0.0.1:8000"

if "sidebar_uploader_nonce" not in st.session_state:
    st.session_state.sidebar_uploader_nonce = 0

if "docs_uploader_nonce" not in st.session_state:
    st.session_state.docs_uploader_nonce = 0

# ==============================================================================
# 3. BACKEND SERVICE HELPERS (DIRECT IN-PROCESS & API MODES)
# ==============================================================================

def check_api_server_health(url: str) -> bool:
    """Check if FastAPI backend is reachable."""
    try:
        res = requests.get(f"{url.rstrip('/')}/", timeout=3.0)
        return res.status_code == 200 and res.json().get("status") == "running"
    except Exception:
        return False


def get_available_documents() -> List[Dict[str, Any]]:
    """Retrieve list of uploaded documents either directly or via API."""
    if st.session_state.backend_mode == "FastAPI REST API":
        try:
            res = requests.get(f"{st.session_state.api_url}/list_documents", timeout=5)
            if res.status_code == 200:
                return res.json().get("documents", [])
        except Exception as e:
            st.sidebar.error(f"Failed to query API: {e}")
            return []

    # Fallback to direct Python service
    try:
        from app.services.document_storage import list_documents
        docs = list_documents()
        result = []
        for doc in docs:
            # count chunks if available
            chunk_file = CHUNKS_DIR / f"{doc.document_id}.jsonl"
            chunk_count = 0
            if chunk_file.is_file():
                with chunk_file.open("r", encoding="utf-8") as f:
                    chunk_count = sum(1 for line in f if line.strip())

            result.append({
                "document_id": doc.document_id,
                "filename": doc.filename,
                "size_bytes": doc.size_bytes,
                "chunk_count": chunk_count,
            })
        return result
    except Exception as e:
        logger.exception("Error listing documents directly")
        return []


def process_document_upload(
    uploaded_file, progress_bar, status_text
) -> Dict[str, Any]:
    """Execute end-to-end ingestion pipeline: Docling -> Chunks -> Embeddings -> Pinecone."""
    filename = Path(uploaded_file.name).name
    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported format '{extension}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}")

    file_bytes = uploaded_file.getvalue()
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    if st.session_state.backend_mode == "FastAPI REST API":
        status_text.text("Uploading and indexing via FastAPI...")
        progress_bar.progress(30)
        files = {"file": (filename, file_bytes, "application/octet-stream")}
        res = requests.post(f"{st.session_state.api_url}/upload", files=files, timeout=300)
        if not res.ok:
            raise RuntimeError(f"API Error ({res.status_code}): {res.text}")
        progress_bar.progress(100)
        status_text.text("Document uploaded & indexed successfully!")
        return res.json()

    # Direct in-process execution with step-by-step UI progress
    from app.services.chunking import prepare_chunk_records, save_chunks_jsonl
    from app.services.document_parser import (
        parse_document,
        save_extracted_markdown,
        save_original_document,
    )
    from scripts.generate_embeddings import main as generate_embeddings
    from scripts.upload_to_pinecone import main as upload_embeddings

    document_id = str(uuid.uuid4())

    # Step 1: Save original file
    status_text.text("Step 1/5: Saving original file...")
    progress_bar.progress(10)
    original_path = save_original_document(document_id, extension, file_bytes)

    # Step 2: Parse with Docling
    status_text.text("Step 2/5: Converting document & extracting Markdown via Docling...")
    progress_bar.progress(30)
    with TemporaryDirectory() as temp_dir:
        temp_file_path = Path(temp_dir) / f"document{extension}"
        temp_file_path.write_bytes(file_bytes)
        markdown_text, chunks_text = parse_document(temp_file_path)

    if not markdown_text or not markdown_text.strip():
        raise ValueError("Docling found no extractable text in the uploaded document.")

    markdown_path = save_extracted_markdown(document_id, markdown_text)

    # Step 3: HybridChunker chunking
    status_text.text(f"Step 3/5: Generating structured chunks ({len(chunks_text)} chunks found)...")
    progress_bar.progress(50)
    chunk_records = prepare_chunk_records(
        document_id=document_id,
        filename=filename,
        extension=extension,
        chunks=chunks_text,
    )
    chunks_path = save_chunks_jsonl(document_id, chunk_records)

    # Step 4: NVIDIA Nemotron Embeddings
    status_text.text("Step 4/5: Generating 2048-d embeddings via NVIDIA Nemotron-3.5-embed-1b...")
    progress_bar.progress(75)
    generate_embeddings(document_id)

    # Step 5: Pinecone Vector Indexing
    status_text.text("Step 5/5: Upserting vectors to Pinecone 'user-documents' index...")
    progress_bar.progress(90)
    upload_embeddings(document_id)

    progress_bar.progress(100)
    status_text.text("Complete! Document is indexed and ready for questions.")

    return {
        "status": "success",
        "document_id": document_id,
        "filename": filename,
        "total_characters": len(markdown_text),
        "total_chunks": len(chunk_records),
    }


def ingest_uploaded_files(
    uploaded_files: List[Any],
) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str]]]:
    """Process one or more uploaded files with shared progress UI."""
    results: List[Dict[str, Any]] = []
    errors: List[Tuple[str, str]] = []
    total = len(uploaded_files)

    progress_bar = st.progress(0)
    status_text = st.empty()

    for idx, uploaded_file in enumerate(uploaded_files, start=1):
        file_label = Path(uploaded_file.name).name
        file_status = st.empty()
        file_progress = st.progress(0)
        status_text.text(f"Processing file {idx}/{total}: {file_label}...")
        try:
            res = process_document_upload(uploaded_file, file_progress, file_status)
            results.append(res)
        except Exception as exc:
            logger.exception("Document ingestion error in Streamlit for %s", file_label)
            errors.append((file_label, str(exc)))
        finally:
            file_status.empty()
            file_progress.empty()
        progress_bar.progress(int((idx / total) * 100))

    status_text.empty()
    progress_bar.empty()
    return results, errors


def format_page_label(item: Dict[str, Any]) -> str:
    """Format a human-readable page label from chunk or source metadata."""
    page_numbers = item.get("page_numbers") or []
    page_no = item.get("page_no")
    if isinstance(page_numbers, list) and len(page_numbers) > 1:
        return f"Pages {page_numbers[0]}–{page_numbers[-1]}"
    if isinstance(page_numbers, list) and len(page_numbers) == 1:
        return f"Page {page_numbers[0]}"
    if page_no is not None:
        return f"Page {page_no}"
    return ""


def format_answer_pages_summary(sources: List[Dict[str, Any]]) -> str:
    """Collect ordered unique page references from retrieved sources."""
    seen: set[int] = set()
    pages: list[int] = []
    for src in sources:
        raw_pages = src.get("page_numbers") or (
            [src["page_no"]] if src.get("page_no") is not None else []
        )
        for p in raw_pages:
            try:
                p_int = int(p)
            except (TypeError, ValueError):
                continue
            if p_int not in seen:
                seen.add(p_int)
                pages.append(p_int)
    if not pages:
        return ""
    return " • Pages: " + ", ".join(str(p) for p in pages)


def render_sources_expander(sources: List[Dict[str, Any]]) -> None:
    """Render retrieved context chunks inside a collapsible expander."""
    if not sources:
        return
    with st.expander(f"📚 Retrieved Context & Evidence ({len(sources)} sources)"):
        for idx, src in enumerate(sources, start=1):
            score_text = ""
            if src.get("reranker_score") is not None:
                score_text = f"Reranker Logit: {src['reranker_score']:.4f}"
            elif src.get("dense_score") is not None:
                score_text = f"Dense Score: {src['dense_score']:.4f}"

            source_name = src.get("source") or "Document"
            chunk_id = src.get("chunk_id", idx)
            page_label = format_page_label(src)
            page_part = f" &bull; {page_label}" if page_label else ""

            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-header">
                        <span class="source-title">[{idx}] {source_name}{page_part} &bull; Chunk #{chunk_id}</span>
                        <span class="source-score">{score_text}</span>
                    </div>
                    <div class="source-text">{src.get('text', '')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def delete_document_by_id(document_id: str) -> bool:
    """Delete all artifacts for an uploaded document."""
    if st.session_state.backend_mode == "FastAPI REST API":
        try:
            res = requests.delete(
                f"{st.session_state.api_url}/remove_document/{document_id}",
                timeout=10,
            )
            return res.status_code == 200
        except Exception as e:
            st.error(f"API Error deleting document: {e}")
            return False

    from app.services.document_storage import remove_document
    return remove_document(document_id)


def clear_qa_memory(session_id: str) -> None:
    """Clear conversation memory for the active QA session."""
    if st.session_state.backend_mode == "FastAPI REST API":
        try:
            requests.delete(
                f"{st.session_state.api_url}/memory/{session_id}",
                timeout=5,
            )
        except Exception:
            logger.debug("Failed clearing remote FastAPI memory for %s", session_id)
        return

    from app.services.memory import conversation_memory
    conversation_memory.clear(session_id)


def execute_qa_query(
    question: str,
    document_id: Optional[str] = None,
    top_k: int = 5,
    max_tokens: int = 512,
    chat_history: Optional[List[Dict[str, Any]]] = None,
    session_id: Optional[str] = None,
    memory_turns: int = 6,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Execute hybrid retrieval + cross-encoder reranking + grounded answer generation."""
    history_payload = [
        {"role": m["role"], "content": m["content"]}
        for m in (chat_history or [])
        if m.get("role") in {"user", "assistant"} and str(m.get("content", "")).strip()
    ]
    if st.session_state.backend_mode == "FastAPI REST API":
        url = (
            f"{st.session_state.api_url}/documents/{document_id}/ask"
            if document_id
            else f"{st.session_state.api_url}/ask_question"
        )
        payload: Dict[str, Any] = {
            "question": question,
            "top_k": top_k,
            "max_tokens": max_tokens,
            "memory_turns": memory_turns,
        }
        if session_id:
            payload["session_id"] = session_id
        if chat_history is not None:
            payload["history"] = history_payload
        res = requests.post(url, json=payload, timeout=60)
        if not res.ok:
            raise RuntimeError(f"API Error ({res.status_code}): {res.text}")
        data = res.json()
        return data.get("answer", ""), data.get("sources", [])

    # Direct in-process
    from app.services.qa_service import answer_document_question
    return answer_document_question(
        document_id=document_id,
        question=question,
        top_k=top_k,
        max_tokens=max_tokens,
        chat_history=history_payload if chat_history is not None else None,
        session_id=session_id,
        memory_turns=memory_turns,
    )


def fetch_pinecone_diagnostics() -> Dict[str, Any]:
    """Retrieve Pinecone vector index stats."""
    try:
        from pinecone import Pinecone
        api_key = os.getenv("PINECONE_API_KEY")
        index_name = os.getenv("PINECONE_UPLOAD_INDEX_NAME", "user-documents")
        if not api_key:
            return {"status": "missing_key", "error": "PINECONE_API_KEY not set"}

        pc = Pinecone(api_key=api_key)
        index = pc.Index(index_name)
        stats = index.describe_index_stats()
        return {
            "status": "connected",
            "index_name": index_name,
            "dimension": getattr(stats, "dimension", 2048),
            "vector_count": getattr(stats, "total_vector_count", 0),
            "metric": getattr(stats, "metric", "cosine"),
        }
    except Exception as e:
        return {"status": "error", "error": str(e)}


# ==============================================================================
# 4. SIDEBAR CONFIGURATION & STATUS
# ==============================================================================

with st.sidebar:
    st.markdown("### ⚙️ Engine Settings")

    # Execution Mode Switcher
    st.session_state.backend_mode = st.radio(
        "Execution Architecture",
        ["Direct Service", "FastAPI REST API"],
        help="Direct Service executes pipelines in-process without requiring a running server. FastAPI mode connects to uvicorn app.main:app.",
    )

    if st.session_state.backend_mode == "FastAPI REST API":
        st.session_state.api_url = st.text_input("FastAPI Endpoint", value=st.session_state.api_url)
        is_api_alive = check_api_server_health(st.session_state.api_url)
        if is_api_alive:
            st.success("🟢 Connected to FastAPI Server")
        else:
            st.warning("🟡 Server unreachable. Make sure 'uvicorn app.main:app --reload' is running.")

    st.markdown("---")

    # Pinecone Index Indicator
    pinecone_info = fetch_pinecone_diagnostics()
    if pinecone_info.get("status") == "connected":
        st.markdown(
            f"""
            <div class="pill-badge">
                <span class="pill-dot"></span>
                <span>Pinecone: <b>{pinecone_info.get('index_name')}</b></span>
            </div>
            <div style="font-size: 11px; color: #94a3b8; margin-left: 4px; margin-bottom: 12px;">
                Vectors: <b>{pinecone_info.get('vector_count', 0)}</b> | Dims: <b>{pinecone_info.get('dimension', 2048)}</b>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="pill-badge">
                <span class="pill-dot warning"></span>
                <span>Pinecone: Disconnected</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Active Models Info
    st.markdown("#### 🤖 Active AI Models")
    st.markdown(
        """
        - **Embedding**: `nvidia/nemotron-3.5-embed-1b` (2048d)
        - **Reranker**: `nvidia/nemotron-3.5-rerank-8b`
        - **Generation**: `nvidia/nemotron-3.5-bolt-e4b`
        - **Parser**: `Docling + HybridChunker` (400t)
        """
    )

    st.markdown("---")

    # Retrieval Tuning
    st.markdown("#### 🎯 Retrieval Tuning")
    retrieval_top_k = st.slider("Top K Retrieved Chunks After Reranking", min_value=1, max_value=20, value=5, step=1)

    st.markdown("#### 🧠 Conversation Memory")
    st.session_state.enable_memory = st.toggle(
        "Remember chat context",
        value=st.session_state.enable_memory,
        key="memory_enabled_toggle",
        help="Use recent Q&A turns to resolve follow-up questions and contextualize retrieval.",
    )
    if st.session_state.enable_memory:
        st.session_state.memory_turns = st.slider(
            "Memory window (turns)",
            min_value=1,
            max_value=12,
            value=st.session_state.memory_turns,
            step=1,
        )
        stored_turns = len(st.session_state.chat_history) // 2
        st.caption(f"Active turns in memory: {min(stored_turns, st.session_state.memory_turns)}")

    st.markdown("---")

    # Quick Upload
    st.markdown("#### 📤 Quick Upload")
    sidebar_files = st.file_uploader(
        "Upload documents",
        type=SUPPORTED_FILE_TYPES,
        accept_multiple_files=True,
        max_upload_size=MAX_UPLOAD_SIZE_MB,
        key=f"sidebar_uploader_{st.session_state.sidebar_uploader_nonce}",
        help="Upload PDF, DOCX, PPTX, XLSX, HTML, Markdown, or TXT files (up to 20 MB each).",
    )
    if sidebar_files:
        st.caption(f"{len(sidebar_files)} file(s) ready to index")
        if st.button(
            "Upload & index",
            key="sidebar_upload_btn",
            type="primary",
            icon=":material/upload_file:",
            width="stretch",
        ):
            ingested, upload_errors = ingest_uploaded_files(sidebar_files)
            for err_name, err_msg in upload_errors:
                st.error(f"❌ {err_name}: {err_msg}")
            if ingested:
                if len(ingested) == 1:
                    st.session_state.selected_document_id = ingested[0]["document_id"]
                st.session_state.sidebar_uploader_nonce += 1
                names = ", ".join(r["filename"] for r in ingested)
                st.success(f"Indexed {names}")
                st.rerun()

    st.markdown("---")

    # Quick actions
    if st.button("🧹 Clear Chat History", width="stretch"):
        clear_qa_memory(st.session_state.qa_session_id)
        st.session_state.chat_history = []
        st.session_state.qa_session_id = str(uuid.uuid4())
        st.rerun()


# ==============================================================================
# 5. MAIN HEADER & HERO BANNER
# ==============================================================================

docs_list = get_available_documents()
total_docs_count = len(docs_list)
total_chunks_count = sum(d.get("chunk_count", 0) for d in docs_list)

st.markdown(
    f"""
    <div class="hero-container">
        <div class="hero-title">RAG Intelligence Studio</div>
        <div class="hero-subtitle">
            Hybrid Retrieval (Dense + BM25) • Reciprocal Rank Fusion • Cross-Encoder Reranking • Citation-Backed Neural QA
        </div>
        <div>
            <span class="pill-badge"><span class="pill-dot"></span> Docling Ingestion Active</span>
            <span class="pill-badge"><span class="pill-dot"></span> Pinecone 2048-d</span>
            <span class="pill-badge"><span class="pill-dot"></span> NVIDIA Nemotron-3.5</span>
            <span class="pill-badge"><span class="pill-dot"></span> Mode: {st.session_state.backend_mode}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Header metric summary
col_m1, col_m2, col_m3, col_m4 = st.columns(4)
with col_m1:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-num">{total_docs_count}</div>
            <div class="metric-label">Stored Documents</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_m2:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-num">{total_chunks_count}</div>
            <div class="metric-label">Processed Chunks</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_m3:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-num">{pinecone_info.get('vector_count', 0)}</div>
            <div class="metric-label">Vectors in Pinecone</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col_m4:
    st.markdown(
        """
        <div class="metric-card">
            <div class="metric-num">2-Stage</div>
            <div class="metric-label">Hybrid + Reranking</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# ==============================================================================
# 6. APP WORKSPACE TABS
# ==============================================================================

tab_chat, tab_docs, tab_inspector, tab_architecture = st.tabs(
    [
        "💬 Interactive Q&A",
        "📄 Document Ingestion & Library",
        "🔬 Document Inspector",
        "📊 System Architecture",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: INTERACTIVE Q&A & CHAT
# ------------------------------------------------------------------------------
with tab_chat:
    # Document Scope Selection
    scope_col1, scope_col2 = st.columns([2, 1])

    with scope_col1:
        doc_options = {"all": "🌐 All Uploaded Documents (Cross-Document Search)"}
        for d in docs_list:
            doc_options[d["document_id"]] = f"📄 {d['filename']} ({d.get('chunk_count', 0)} chunks)"

        selected_scope_key = st.selectbox(
            "Question Scope",
            options=list(doc_options.keys()),
            format_func=lambda k: doc_options[k],
            index=0 if not st.session_state.selected_document_id else (
                list(doc_options.keys()).index(st.session_state.selected_document_id)
                if st.session_state.selected_document_id in doc_options else 0
            ),
            help="Choose whether to search across the entire knowledge base or restrict answers to one specific document.",
        )
        target_doc_id = None if selected_scope_key == "all" else selected_scope_key

    with scope_col2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if total_docs_count == 0:
            st.info("💡 Attach a file in the chat bar below, use Quick Upload in the sidebar, or open the **Document Ingestion** tab.")

    # Prompt suggestions chips
    chosen_sample: Optional[str] = None
    if total_docs_count > 0:
        st.markdown("<p style='font-size: 13px; color: #94a3b8; margin-bottom: 6px;'>Suggested queries:</p>", unsafe_allow_html=True)
        sample_cols = st.columns(4)
        sample_queries = [
            "What are the main concepts?",
            "Explain the core methodology.",
            "What are the key findings or conclusions?",
            "What are the limitations or challenges?",
        ]
        for i, col in enumerate(sample_cols):
            with col:
                if st.button(sample_queries[i], key=f"sample_q_{i}", width="stretch"):
                    chosen_sample = sample_queries[i]

    # Render previous chat messages
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"], avatar="🧑‍💻" if msg["role"] == "user" else "🤖"):
            st.markdown(msg["content"])
            if msg.get("time") is not None and msg.get("sources") is not None:
                pages_summary = format_answer_pages_summary(msg["sources"])
                st.caption(
                    f"⚡ Generated in {msg['time']:.2f}s using {len(msg['sources'])} reranked passages.{pages_summary}"
                )
            if msg.get("sources"):
                render_sources_expander(msg["sources"])

    # Chat Input Box with inline file attachment
    chat_submission = st.chat_input(
        "Ask a question or attach documents...",
        accept_file="multiple",
        file_type=SUPPORTED_FILE_TYPES,
        max_upload_size=MAX_UPLOAD_SIZE_MB,
        key="qa_chat_input",
    )
    user_query = ""
    attached_files: List[Any] = []
    if chat_submission:
        user_query = (chat_submission.text or "").strip()
        attached_files = list(chat_submission.files or [])
    elif chosen_sample:
        user_query = chosen_sample

    if user_query or attached_files:
        attachment_names = [Path(f.name).name for f in attached_files]
        display_user_msg = user_query
        if attachment_names:
            files_badge = ", ".join(f"`{name}`" for name in attachment_names)
            display_user_msg = (
                f"📎 Attached: {files_badge}\n\n{user_query}"
                if user_query
                else f"📎 Uploaded file(s): {files_badge}"
            )

        prior_history = (
            list(st.session_state.chat_history)
            if st.session_state.enable_memory
            else None
        )
        st.session_state.chat_history.append({"role": "user", "content": display_user_msg})
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(display_user_msg)

        with st.chat_message("assistant", avatar="🤖"):
            ingested_docs: List[Dict[str, Any]] = []
            upload_errors: List[Tuple[str, str]] = []

            if attached_files:
                with st.status("Indexing uploaded file(s)...", expanded=True) as upload_status:
                    ingested_docs, upload_errors = ingest_uploaded_files(attached_files)
                    for doc_res in ingested_docs:
                        st.write(
                            f"✅ **{doc_res['filename']}** — {doc_res['total_chunks']} chunks indexed"
                        )
                    for err_name, err_msg in upload_errors:
                        st.error(f"❌ {err_name}: {err_msg}")
                    if ingested_docs and not upload_errors:
                        upload_status.update(
                            label=f"Indexed {len(ingested_docs)} document(s)",
                            state="complete",
                            expanded=False,
                        )
                    elif upload_errors and not ingested_docs:
                        upload_status.update(label="File upload failed", state="error")
                    else:
                        upload_status.update(
                            label=f"Indexed {len(ingested_docs)} file(s) with {len(upload_errors)} error(s)",
                            state="complete",
                        )

                if len(ingested_docs) == 1:
                    target_doc_id = ingested_docs[0]["document_id"]
                    st.session_state.selected_document_id = target_doc_id

            if user_query and (not attached_files or ingested_docs or total_docs_count > 0):
                with st.spinner("Retrieving dense & sparse candidates, reranking with Cross-Encoder, and generating answer..."):
                    try:
                        start_time = time.time()
                        answer, sources = execute_qa_query(
                            question=user_query,
                            document_id=target_doc_id,
                            top_k=retrieval_top_k,
                            chat_history=prior_history,
                            session_id=(
                                st.session_state.qa_session_id
                                if st.session_state.enable_memory
                                else None
                            ),
                            memory_turns=st.session_state.memory_turns,
                        )
                        elapsed = time.time() - start_time

                        st.markdown(answer)
                        pages_summary = format_answer_pages_summary(sources)
                        st.caption(
                            f"⚡ Generated in {elapsed:.2f}s using {len(sources)} reranked passages.{pages_summary}"
                        )
                        render_sources_expander(sources)

                        st.session_state.chat_history.append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "sources": sources,
                                "time": elapsed,
                            }
                        )
                        if ingested_docs:
                            st.rerun()
                    except Exception as e:
                        st.error(f"Error answering question: {e}")
                        logger.exception("Failed answering question in Streamlit")
            elif ingested_docs:
                summary_lines = [
                    f"- **{d['filename']}** (`{d['total_chunks']}` chunks)"
                    for d in ingested_docs
                ]
                reply = "Uploaded and indexed:\n" + "\n".join(summary_lines) + "\n\nAsk a question below to query your document(s)."
                st.session_state.chat_history.append({"role": "assistant", "content": reply})
                st.rerun()
            elif user_query:
                st.warning("No documents are currently indexed to answer your question. Please fix the upload error above and try again.")


# ------------------------------------------------------------------------------
# TAB 2: DOCUMENT INGESTION & LIBRARY
# ------------------------------------------------------------------------------
with tab_docs:
    st.markdown("### 📤 Document Ingestion Pipeline")
    st.markdown(
        "Upload files to parse with **Docling**, segment using **HybridChunker**, "
        "compute **NVIDIA Nemotron embeddings**, and index vectors in **Pinecone**."
    )

    upload_col, info_col = st.columns([3, 2])

    with upload_col:
        uploaded_files = st.file_uploader(
            "Choose document(s)",
            type=SUPPORTED_FILE_TYPES,
            accept_multiple_files=True,
            max_upload_size=MAX_UPLOAD_SIZE_MB,
            key=f"docs_uploader_{st.session_state.docs_uploader_nonce}",
            help="Supported formats: PDF, DOCX, PPTX, XLSX, HTML, Markdown, Plain Text (up to 20 MB each).",
        )

        if uploaded_files:
            for uf in uploaded_files:
                st.write(f"📁 Selected: **{uf.name}** ({uf.size / 1024:.1f} KB)")
            if st.button("🚀 Process & Index Document(s)", type="primary", width="stretch"):
                ingested, upload_errors = ingest_uploaded_files(uploaded_files)
                for err_name, err_msg in upload_errors:
                    st.error(f"❌ Ingestion failed for **{err_name}**: {err_msg}")
                if ingested:
                    total_new_chunks = sum(r.get("total_chunks", 0) for r in ingested)
                    names = ", ".join(r.get("filename", "") for r in ingested)
                    if len(ingested) == 1:
                        st.session_state.selected_document_id = ingested[0]["document_id"]
                    st.session_state.docs_uploader_nonce += 1
                    st.success(
                        f"✅ Successfully processed **{names}**! "
                        f"Generated **{total_new_chunks}** structured chunks and uploaded embeddings to Pinecone."
                    )
                    time.sleep(1.0)
                    st.rerun()

    with info_col:
        st.markdown(
            """
            <div style="background: rgba(30, 41, 59, 0.4); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 10px; padding: 18px;">
                <h4 style="margin-top: 0; color: #38bdf8;">🔄 Automated Ingestion Flow</h4>
                <ol style="font-size: 13px; color: #cbd5e1; padding-left: 20px; line-height: 1.8;">
                    <li><b>Atomic Storage</b>: Original file saved with a unique UUID.</li>
                    <li><b>Docling Conversion</b>: Deep layout extraction to Markdown.</li>
                    <li><b>HybridChunking</b>: Semantic token window chunks (max 400 tokens).</li>
                    <li><b>NVIDIA Embeddings</b>: 2048-d passage vectors generated in batches.</li>
                    <li><b>Pinecone Upsert</b>: Vectors indexed with metadata for hybrid search.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### 📚 Knowledge Base Library")

    if not docs_list:
        st.info("No documents uploaded yet. Ingest a document above to get started.")
    else:
        for doc in docs_list:
            doc_id = doc["document_id"]
            filename = doc["filename"]
            size_kb = doc["size_bytes"] / 1024
            chunk_count = doc.get("chunk_count", 0)

            c1, c2, c3, c4 = st.columns([4, 2, 2, 2])
            with c1:
                st.markdown(f"**📄 {filename}**")
                st.caption(f"ID: `{doc_id}`")
            with c2:
                st.markdown(f"**{size_kb:.1f} KB**")
                st.caption("File Size")
            with c3:
                st.markdown(f"**{chunk_count} Chunks**")
                st.caption("Docling HybridChunker")
            with c4:
                col_btn1, col_btn2 = st.columns(2)
                with col_btn1:
                    if st.button("💬 Query", key=f"query_{doc_id}", help="Target this document in chat"):
                        st.session_state.selected_document_id = doc_id
                        st.rerun()
                with col_btn2:
                    if st.button("🗑️ Delete", key=f"del_{doc_id}", help="Remove all artifacts"):
                        if delete_document_by_id(doc_id):
                            if st.session_state.selected_document_id == doc_id:
                                st.session_state.selected_document_id = None
                            st.success(f"Deleted {filename}")
                            time.sleep(0.8)
                            st.rerun()
                        else:
                            st.error("Failed to delete document.")
            st.divider()


# ------------------------------------------------------------------------------
# TAB 3: DOCUMENT INSPECTOR
# ------------------------------------------------------------------------------
with tab_inspector:
    st.markdown("### 🔬 Document Inspector")
    st.markdown("Inspect extracted Docling Markdown text and structured JSONL chunks.")

    if not docs_list:
        st.info("No documents available to inspect.")
    else:
        inspect_doc_options = {d["document_id"]: f"{d['filename']} ({d['document_id'][:8]}...)" for d in docs_list}
        inspect_doc_id = st.selectbox(
            "Select document to inspect:",
            options=list(inspect_doc_options.keys()),
            format_func=lambda k: inspect_doc_options[k],
        )

        if inspect_doc_id:
            md_file = EXTRACTED_TEXT_DIR / f"{inspect_doc_id}.md"
            chunks_file = CHUNKS_DIR / f"{inspect_doc_id}.jsonl"

            inspect_view = st.radio("View Mode", ["Extracted Markdown", "Chunk Records & JSONL", "Original File Info"], horizontal=True)

            if inspect_view == "Extracted Markdown":
                if md_file.is_file():
                    content = md_file.read_text(encoding="utf-8")
                    st.caption(f"File: `{md_file.name}` | Total Length: {len(content):,} characters")
                    render_mode = st.radio("Display As", ["Formatted Markdown", "Raw Source"], horizontal=True)
                    if render_mode == "Formatted Markdown":
                        st.markdown(content)
                    else:
                        st.code(content, language="markdown")
                else:
                    st.warning("Extracted markdown file not found on disk.")

            elif inspect_view == "Chunk Records & JSONL":
                if chunks_file.is_file():
                    chunks = []
                    with chunks_file.open("r", encoding="utf-8") as f:
                        for line in f:
                            if line.strip():
                                chunks.append(json.loads(line))

                    st.write(f"Total Chunks: **{len(chunks)}**")
                    search_kw = st.text_input("Filter chunks by keyword:", "")

                    filtered_chunks = [
                        c for c in chunks
                        if not search_kw or search_kw.lower() in c.get("text", "").lower()
                    ]

                    st.caption(f"Displaying {len(filtered_chunks)} of {len(chunks)} chunks.")

                    for c in filtered_chunks[:30]:
                        c_id = c.get("id")
                        meta = c.get("metadata", {})
                        chunk_idx = meta.get("chunk_id")
                        page_label = format_page_label(meta)
                        page_part = f" &bull; {page_label}" if page_label else ""
                        st.markdown(
                            f"""
                            <div class="source-card">
                                <div class="source-header">
                                    <span class="source-title">Chunk #{chunk_idx}{page_part} &bull; ID: <code>{c_id}</code></span>
                                    <span class="source-score">{len(c.get('text', ''))} chars</span>
                                </div>
                                <div class="source-text">{c.get('text', '')}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    if len(filtered_chunks) > 30:
                        st.info("Showing first 30 chunks. Use search above to narrow down results.")
                else:
                    st.warning("Chunks file not found.")

            elif inspect_view == "Original File Info":
                orig_files = list(ORIGINAL_DOCS_DIR.glob(f"{inspect_doc_id}.*"))
                if orig_files:
                    target_file = orig_files[0]
                    st.write(f"Original File Path: `{target_file}`")
                    st.write(f"File Size: {target_file.stat().st_size / 1024:.2f} KB")
                    st.write(f"Created: {datetime.fromtimestamp(target_file.stat().st_ctime)}")
                else:
                    st.warning("Original document file not found.")


# ------------------------------------------------------------------------------
# TAB 4: SYSTEM ARCHITECTURE
# ------------------------------------------------------------------------------
with tab_architecture:
    st.markdown("### 📊 System Architecture")

    diag_col1, diag_col2 = st.columns(2)

    with diag_col1:
        st.markdown("#### 🔑 Environment & Credentials")
        nv_key = os.getenv("NVIDIA_API_KEY", "")
        pc_key = os.getenv("PINECONE_API_KEY", "")
        pc_index = os.getenv("PINECONE_UPLOAD_INDEX_NAME", "user-documents")
        chat_model = os.getenv("NVIDIA_CHAT_MODEL", "nvidia/nemotron-3.5-bolt-e4b")
        embed_model = os.getenv("NVIDIA_EMBEDDING_MODEL", "nvidia/nemotron-3.5-embed-1b")

        st.write(f"**NVIDIA API Key**: {'✅ Configured (' + nv_key[:6] + '...)' if nv_key else '❌ Missing'}")
        st.write(f"**Pinecone API Key**: {'✅ Configured (' + pc_key[:6] + '...)' if pc_key else '❌ Missing'}")
        st.write(f"**Pinecone Index**: `{pc_index}`")
        st.write(f"**Chat Model**: `{chat_model}`")
        st.write(f"**Embedding Model**: `{embed_model}`")

    with diag_col2:
        st.markdown("#### 💾 Local Storage Directories")
        for name, folder in [
            ("Original Files", ORIGINAL_DOCS_DIR),
            ("Extracted Markdown", EXTRACTED_TEXT_DIR),
            ("JSONL Chunks", CHUNKS_DIR),
            ("Embeddings Cache", EMBEDDINGS_DIR),
        ]:
            count = len(list(folder.glob("*"))) if folder.exists() else 0
            st.write(f"• **{name}** (`{folder.name}/`): {count} files")

    st.markdown("---")
    st.markdown("#### 🏗️ End-to-End Pipeline Architecture")

    st.markdown(
        """
        ```text
        [User Document: PDF / DOCX / PPTX / XLSX / HTML / MD / TXT]
                                 │
                                 ▼
                     Docling DocumentConverter
                     (Full layout parsing & Markdown export)
                                 │
                                 ▼
                     Docling HybridChunker
                     (Token-aware semantic chunks, 400 tokens max)
                                 │
                                 ├──────────────────────────────────┐
                                 ▼                                  ▼
                   NVIDIA Nemotron-3.5-embed-1b              BM25Okapi Index
                   (2048-dimensional dense vectors)         (Lexical inverted index)
                                 │                                  │
                                 ▼                                  │
                   Pinecone Vector Database                         │
                   (Index: user-documents)                         │
                                 │                                  │
        ─────────────────────────┼──────────────────────────────────┼────────────────────────
        Query Execution Stage:   ▼                                  ▼
                            Dense Retrieval                    BM25 Retrieval
                            (Top 50 Candidates)                (Top 50 Candidates)
                                 │                                  │
                                 └─────────────────┬────────────────┘
                                                   ▼
                                       Reciprocal Rank Fusion (RRF)
                                       (Combines rank scores: 1 / (60 + rank))
                                                   │
                                                   ▼
                                       NVIDIA Nemotron-3.5-rerank-8b
                                       (Cross-Encoder computes relevance logits)
                                                   │
                                                   ▼
                                       Top-K Reranked Context Passages
                                                   │
                                                   ▼
                                       NVIDIA Nemotron-3.5-bolt-e4b
                                       (Grounded citation-backed generation [1], [2]...)
        ```
        """
    )

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #64748b; font-size: 12px;'>"
    "RAG Intelligence Studio • Powered by Docling, Pinecone, and NVIDIA Nemotron"
    "</div>",
    unsafe_allow_html=True,
)
