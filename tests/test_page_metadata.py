"""Tests for page_no metadata propagation across parsing, retrieval, API, and UI."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.services.chunking import prepare_chunk_records
from app.services.document_parser import extract_chunk_page_numbers
from scripts.generate_answer import _format_page_label, generate_answer
from scripts.hybrid_retrieve import (
    _normalize_page_no,
    _normalize_page_numbers,
    load_contexts,
    reciprocal_rank_fusion,
)


class PageMetadataTests(unittest.TestCase):
    """Verify page_no extraction, storage, retrieval, answer prompt, API, and UI."""

    def test_extract_chunk_page_numbers(self) -> None:
        chunk = SimpleNamespace(
            meta=SimpleNamespace(
                doc_items=[
                    SimpleNamespace(prov=[SimpleNamespace(page_no=3)]),
                    SimpleNamespace(prov=[SimpleNamespace(page_no=2), SimpleNamespace(page_no=3)]),
                ]
            )
        )
        self.assertEqual(extract_chunk_page_numbers(chunk), [2, 3])
        self.assertEqual(extract_chunk_page_numbers(SimpleNamespace(meta=None)), [])

    def test_prepare_chunk_records_preserves_page_metadata(self) -> None:
        records = prepare_chunk_records(
            document_id="doc-1",
            filename="notes.pdf",
            extension=".pdf",
            chunks=[
                {"text": "First chunk", "page_no": 1, "page_numbers": [1]},
                {"text": "Spanning chunk", "page_no": 2, "page_numbers": [2, 3]},
                "Plain string chunk",
            ],
        )
        self.assertEqual(records[0]["metadata"]["page_no"], 1)
        self.assertEqual(records[0]["metadata"]["page_numbers"], [1])
        self.assertEqual(records[1]["metadata"]["page_no"], 2)
        self.assertEqual(records[1]["metadata"]["page_numbers"], [2, 3])
        self.assertNotIn("page_no", records[2]["metadata"])

    def test_hybrid_retrieve_normalization_and_rrf_backfill(self) -> None:
        self.assertEqual(_normalize_page_no(4.0), 4)
        self.assertEqual(_normalize_page_no("5"), 5)
        self.assertIsNone(_normalize_page_no(None))
        self.assertEqual(_normalize_page_numbers(["2", 3.0, 2], 1), [2, 3])

        dense = [
            {
                "id": "c1",
                "document_id": "d1",
                "source": "doc.pdf",
                "chunk_id": 0,
                "page_no": None,
                "page_numbers": [],
                "text": "hello",
            }
        ]
        bm25 = [
            {
                "id": "c1",
                "document_id": "d1",
                "source": "doc.pdf",
                "chunk_id": 0,
                "page_no": 7,
                "page_numbers": [7, 8],
                "text": "hello",
            }
        ]
        fused = reciprocal_rank_fusion(dense, bm25)
        self.assertEqual(fused[0]["page_no"], 7)
        self.assertEqual(fused[0]["page_numbers"], [7, 8])

    def test_load_contexts_reads_page_no(self) -> None:
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            chunk_file = tmp_dir / "doc-123.jsonl"
            chunk_file.write_text(
                '{"id": "doc-123_chunk_0", "text": "Content", "metadata": {"document_id": "doc-123", "source": "a.pdf", "chunk_id": 0, "page_no": 4, "page_numbers": [4, 5]}}\n',
                encoding="utf-8",
            )
            with patch("scripts.hybrid_retrieve.CHUNKS_DIR", tmp_dir):
                records = load_contexts("doc-123")
            self.assertEqual(records[0]["page_no"], 4)
            self.assertEqual(records[0]["page_numbers"], [4, 5])

    def test_generate_answer_includes_page_in_prompt(self) -> None:
        self.assertEqual(_format_page_label({"page_no": 3}), "Page 3")
        self.assertEqual(_format_page_label({"page_no": 3, "page_numbers": [3, 4]}), "Pages 3-4")

        mock_resp = MagicMock()
        mock_resp.ok = True
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "Answer [1] (Page 6)."}}]
        }

        with patch("scripts.generate_answer.API_KEY", "test-key"), patch(
            "scripts.generate_answer.requests.post", return_value=mock_resp
        ) as mock_post:
            answer = generate_answer(
                "What is X?",
                [{"text": "X is Y.", "source": "a.pdf", "chunk_id": 2, "page_no": 6, "page_numbers": [6]}],
            )
        self.assertEqual(answer, "Answer [1] (Page 6).")
        sent_payload = mock_post.call_args.kwargs["json"]
        user_content = sent_payload["messages"][1]["content"]
        self.assertIn("a.pdf, Page 6, chunk 2", user_content)

    def test_fastapi_ask_endpoints_return_page_no(self) -> None:
        mocked_sources = [
            {
                "document_id": "doc-1",
                "chunk_id": 1,
                "page_no": 9,
                "page_numbers": [9],
                "source": "guide.pdf",
                "text": "Sample text",
                "reranker_score": 0.95,
            }
        ]
        client = TestClient(app)
        with patch(
            "app.routes.document_routes.answer_document_question",
            return_value=("Grounded answer [1] (Page 9).", mocked_sources),
        ):
            res_all = client.post("/ask_question", json={"question": "test?", "top_k": 3})
            self.assertEqual(res_all.status_code, 200)
            self.assertEqual(res_all.json()["sources"][0]["page_no"], 9)
            self.assertEqual(res_all.json()["sources"][0]["page_numbers"], [9])

            res_doc = client.post("/documents/doc-1/ask", json={"question": "test?", "top_k": 3})
            self.assertEqual(res_doc.status_code, 200)
            self.assertEqual(res_doc.json()["sources"][0]["page_no"], 9)
            self.assertEqual(res_doc.json()["sources"][0]["page_numbers"], [9])

        with patch("app.routes.document_routes.list_documents", return_value=[]):
            res_list = client.get("/list_documents")
            self.assertEqual(res_list.status_code, 200)
            self.assertEqual(res_list.json()["documents"], [])

        with patch("app.routes.document_routes.remove_document", return_value=True):
            res_del = client.delete("/remove_document/doc-1")
            self.assertEqual(res_del.status_code, 200)

    def test_streamlit_renders_page_numbers_in_chat(self) -> None:
        from streamlit.testing.v1 import AppTest

        app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
        at = AppTest.from_file(str(app_path), default_timeout=15)
        at.session_state["chat_history"] = [
            {"role": "user", "content": "What is Gini?"},
            {
                "role": "assistant",
                "content": "Gini measures impurity [1] (Page 12).",
                "time": 1.23,
                "sources": [
                    {
                        "source": "notes.pdf",
                        "chunk_id": 4,
                        "page_no": 12,
                        "page_numbers": [12],
                        "reranker_score": 4.2,
                        "text": "Gini index definition...",
                    }
                ],
            },
        ]
        with patch("requests.get", side_effect=OSError("offline")), patch(
            "pinecone.Pinecone", side_effect=OSError("offline")
        ):
            at.run()

        self.assertFalse(at.exception)
        captions = [c.value for c in at.caption]
        self.assertTrue(any("Pages: 12" in c for c in captions), captions)
        markdowns = [m.value for m in at.markdown]
        self.assertTrue(any("Page 12" in m for m in markdowns), markdowns)


if __name__ == "__main__":
    unittest.main()
