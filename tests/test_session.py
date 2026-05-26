"""Tests for session persistence."""

import os
import tempfile

from hiz_agent.llm.types import ChatMessage
from hiz_agent.session.store import SessionStore


def test_session_store_roundtrip() -> None:
    """Session store should persist and reload chat history."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        store = SessionStore(f"sqlite:///{db_path}")
        session_id = store.create_session()
        messages = [
            ChatMessage(role="user", content="hello"),
            ChatMessage(role="assistant", content="hi there"),
        ]
        store.save_messages(session_id, messages)
        loaded = store.get_messages(session_id)
        assert len(loaded) == 2
        assert loaded[0].content == "hello"
        assert loaded[1].content == "hi there"
