"""Thread-safe in-memory conversation history management for multi-turn QA."""

from collections.abc import Sequence
from threading import RLock
from typing import Any


DEFAULT_MAX_TURNS = 10


def normalize_history(
    history: Sequence[dict[str, Any]] | None,
    max_turns: int | None = DEFAULT_MAX_TURNS,
) -> list[dict[str, str]]:
    """Normalize raw chat messages to bounded user/assistant turn dictionaries."""
    if not history:
        return []

    normalized: list[dict[str, str]] = []
    for item in history:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            continue
        cleaned = content.strip()
        if cleaned:
            normalized.append({"role": role, "content": cleaned})

    if max_turns is not None and max_turns > 0:
        max_messages = max_turns * 2
        if len(normalized) > max_messages:
            normalized = normalized[-max_messages:]
    elif max_turns == 0:
        return []

    return normalized


class ConversationMemoryStore:
    """In-memory session store preserving recent Q&A turns per session_id."""

    def __init__(self, max_turns: int = DEFAULT_MAX_TURNS) -> None:
        self._max_turns = max_turns
        self._sessions: dict[str, list[dict[str, str]]] = {}
        self._lock = RLock()

    def get_messages(
        self,
        session_id: str,
        max_turns: int | None = None,
    ) -> list[dict[str, str]]:
        """Return a copy of recent conversation turns for a session."""
        if not session_id or not session_id.strip():
            return []
        limit = self._max_turns if max_turns is None else max_turns
        with self._lock:
            messages = list(self._sessions.get(session_id, []))
        return normalize_history(messages, max_turns=limit)

    def append_turn(self, session_id: str, question: str, answer: str) -> None:
        """Append one user/assistant Q&A pair and trim to the configured window."""
        if not session_id or not session_id.strip():
            return
        q_clean = question.strip()
        a_clean = answer.strip()
        if not q_clean or not a_clean:
            return
        with self._lock:
            history = self._sessions.setdefault(session_id, [])
            history.append({"role": "user", "content": q_clean})
            history.append({"role": "assistant", "content": a_clean})
            max_messages = self._max_turns * 2
            if len(history) > max_messages:
                self._sessions[session_id] = history[-max_messages:]

    def clear(self, session_id: str) -> bool:
        """Delete stored history for a session. Returns True if it existed."""
        if not session_id or not session_id.strip():
            return False
        with self._lock:
            return self._sessions.pop(session_id, None) is not None


conversation_memory = ConversationMemoryStore()
