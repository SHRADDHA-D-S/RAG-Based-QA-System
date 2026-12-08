"""Tests for multi-turn conversation memory across QA service, API, and Streamlit."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.services.memory import ConversationMemoryStore, normalize_history
from app.services.qa_service import answer_document_question
from scripts.generate_answer import contextualize_question, generate_answer


class ConversationMemoryTests(unittest.TestCase):
    """Verify conversation memory store, query rewriting, QA service, API, and UI."""

    def test_memory_store_window_and_clear(self) -> None:
        store = ConversationMemoryStore(max_turns=2)
        store.append_turn("s1", "Q1", "A1")
        store.append_turn("s1", "Q2", "A2")
        store.append_turn("s1", "Q3", "A3")

        msgs = store.get_messages("s1")
        self.assertEqual(
            msgs,
            [
                {"role": "user", "content": "Q2"},
                {"role": "assistant", "content": "A2"},
                {"role": "user", "content": "Q3"},
                {"role": "assistant", "content": "A3"},
            ],
        )
        self.assertEqual(len(store.get_messages("s1", max_turns=1)), 2)
        self.assertTrue(store.clear("s1"))
        self.assertFalse(store.clear("s1"))
        self.assertEqual(store.get_messages("s1"), [])

    def test_normalize_history_filters_invalid_items(self) -> None:
        raw = [
            {"role": "system", "content": "ignore"},
            {"role": "user", "content": "  First  "},
            {"role": "assistant", "content": ""},
            {"role": "assistant", "content": "Answer"},
        ]
        self.assertEqual(
            normalize_history(raw, max_turns=2),
            [
                {"role": "user", "content": "First"},
                {"role": "assistant", "content": "Answer"},
            ],
        )

    def test_contextualize_and_generate_answer_with_history(self) -> None:
        self.assertEqual(contextualize_question("What is Gini?", []), "What is Gini?")

        with patch(
            "scripts.generate_answer._post_chat_completion",
            side_effect=RuntimeError("sensitive provider response"),
        ):
            with self.assertLogs("scripts.generate_answer", level="WARNING") as logs:
                fallback = contextualize_question(
                    "What is its formula?",
                    [{"role": "user", "content": "Explain Gini index."}],
                )
        self.assertEqual(fallback, "What is its formula?")
        self.assertTrue(
            any("Question contextualization failed" in message for message in logs.output)
        )
        self.assertFalse(any("sensitive provider response" in message for message in logs.output))

        rewrite_resp = MagicMock()
        rewrite_resp.ok = True
        rewrite_resp.json.return_value = {
            "choices": [{"message": {"content": "What is the formula for Gini index?"}}]
        }
        with patch("scripts.generate_answer.API_KEY", "test-key"), patch(
            "scripts.generate_answer.requests.post", return_value=rewrite_resp
        ):
            rewritten = contextualize_question(
                "What is its formula?",
                [{"role": "user", "content": "Explain Gini index."}],
            )
        self.assertEqual(rewritten, "What is the formula for Gini index?")

        answer_resp = MagicMock()
        answer_resp.ok = True
        answer_resp.json.return_value = {
            "choices": [{"message": {"content": "Gini = 1 - sum(p^2) [1] (Page 4)."}}]
        }
        with patch("scripts.generate_answer.API_KEY", "test-key"), patch(
            "scripts.generate_answer.requests.post", return_value=answer_resp
        ) as mock_post:
            ans = generate_answer(
                "What is its formula?",
                [{"text": "Gini = 1 - sum(p^2).", "source": "notes.pdf", "page_no": 4, "chunk_id": 1}],
                chat_history=[
                    {"role": "user", "content": "Explain Gini index."},
                    {"role": "assistant", "content": "Gini measures node impurity."},
                ],
            )
        self.assertEqual(ans, "Gini = 1 - sum(p^2) [1] (Page 4).")
        sent_messages = mock_post.call_args.kwargs["json"]["messages"]
        self.assertEqual(sent_messages[1], {"role": "user", "content": "Explain Gini index."})
        self.assertEqual(sent_messages[2], {"role": "assistant", "content": "Gini measures node impurity."})
        self.assertEqual(sent_messages[3]["role"], "user")

    def test_qa_service_persists_session_memory(self) -> None:
        fresh_store = ConversationMemoryStore(max_turns=5)
        with TemporaryDirectory() as tmp:
            chunks_dir = Path(tmp)
            (chunks_dir / "doc1.jsonl").write_text('{"id":"doc1_chunk_0","text":"hi"}\n', encoding="utf-8")

            with patch("app.services.qa_service.CHUNKS_DIR", chunks_dir), patch(
                "app.services.qa_service.conversation_memory", fresh_store
            ), patch(
                "scripts.hybrid_retrieve.hybrid_search",
                return_value=[{"text": "Decision trees split nodes.", "source": "a.pdf", "chunk_id": 0}],
            ) as mock_search, patch(
                "scripts.generate_answer.contextualize_question",
                return_value="Why are decision trees used?",
            ) as mock_ctx, patch(
                "scripts.generate_answer.generate_answer",
                side_effect=["Answer 1", "Answer 2"],
            ) as mock_gen:
                ans1, _ = answer_document_question("doc1", "What is a decision tree?", session_id="sess-1")
                self.assertEqual(ans1, "Answer 1")
                mock_ctx.assert_not_called()
                mock_search.assert_called_once_with("What is a decision tree?", "doc1", top_k=5)

                ans2, _ = answer_document_question("doc1", "Why are they used?", session_id="sess-1")
                self.assertEqual(ans2, "Answer 2")
                mock_ctx.assert_called_once()
                mock_search.assert_called_with("Why are decision trees used?", "doc1", top_k=5)
                self.assertEqual(len(mock_gen.call_args.kwargs["chat_history"]), 2)
                self.assertEqual(len(fresh_store.get_messages("sess-1")), 4)

    def test_fastapi_memory_endpoints(self) -> None:
        fresh_store = ConversationMemoryStore(max_turns=5)
        client = TestClient(app)

        with patch("app.routes.document_routes.conversation_memory", fresh_store), patch(
            "app.services.qa_service.conversation_memory", fresh_store
        ), patch(
            "app.routes.document_routes.answer_document_question",
            side_effect=[
                ("First answer", []),
                ("Follow-up answer", []),
            ],
        ) as mock_qa:
            with self.assertLogs("app.routes.document_routes", level="INFO") as logs:
                res1 = client.post(
                    "/ask_question",
                    json={"question": "First?", "session_id": "api-sess-1"},
                )
            self.assertEqual(res1.status_code, 200)
            self.assertTrue(
                any(
                    "Question answered: scope=all sources=0" in message
                    for message in logs.output
                )
            )
            self.assertFalse(any("First?" in message for message in logs.output))
            self.assertEqual(res1.json()["session_id"], "api-sess-1")
            self.assertEqual(mock_qa.call_args.args[5], "api-sess-1")

            fresh_store.append_turn("api-sess-1", "First?", "First answer")
            mem_res = client.get("/memory/api-sess-1")
            self.assertEqual(mem_res.status_code, 200)
            self.assertEqual(mem_res.json()["turn_count"], 1)

            del_res = client.delete("/memory/api-sess-1")
            self.assertEqual(del_res.status_code, 200)
            self.assertTrue(del_res.json()["cleared"])

            mem_res_after = client.get("/memory/api-sess-1")
            self.assertEqual(mem_res_after.json()["turn_count"], 0)

    def test_streamlit_memory_controls_render(self) -> None:
        from streamlit.testing.v1 import AppTest

        app_path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
        at = AppTest.from_file(str(app_path), default_timeout=15)
        at.session_state["chat_history"] = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there", "time": 0.5, "sources": []},
        ]
        with patch("requests.get", side_effect=OSError("offline")), patch(
            "pinecone.Pinecone", side_effect=OSError("offline")
        ):
            at.run()

        self.assertFalse(at.exception)
        self.assertTrue(at.toggle[0].value)
        captions = [c.value for c in at.caption]
        self.assertTrue(any("Active turns in memory: 1" in c for c in captions), captions)


if __name__ == "__main__":
    unittest.main()
