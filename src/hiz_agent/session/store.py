"""SQLite-backed session storage."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import DateTime, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from hiz_agent.llm.types import ChatMessage


class Base(DeclarativeBase):
    """SQLAlchemy declarative base."""


class SessionRecord(Base):
    """Persisted chat session metadata and message history."""

    __tablename__ = "sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    messages_json: Mapped[str] = mapped_column(Text, default="[]")


class SessionStore:
    """CRUD operations for agent sessions."""

    def __init__(self, database_url: str) -> None:
        """Initialize database engine and create tables."""
        _ensure_sqlite_parent_dir(database_url)
        self._engine = create_engine(database_url, future=True)
        Base.metadata.create_all(self._engine)
        self._session_factory = sessionmaker(self._engine, expire_on_commit=False)

    def create_session(self) -> str:
        """Create a new empty session and return its id."""
        session_id = uuid.uuid4().hex
        now = datetime.now(UTC)
        with self._begin() as db:
            db.add(
                SessionRecord(
                    id=session_id,
                    created_at=now,
                    updated_at=now,
                    messages_json="[]",
                )
            )
            db.commit()
        return session_id

    def get_messages(self, session_id: str) -> list[ChatMessage]:
        """Load message history for a session."""
        with self._begin() as db:
            record = db.get(SessionRecord, session_id)
            if record is None:
                return []
            raw = json.loads(record.messages_json)
            return [_dict_to_message(item) for item in raw]

    def save_messages(self, session_id: str, messages: list[ChatMessage]) -> None:
        """Persist message history for a session."""
        payload = json.dumps(
            [_message_to_dict(message) for message in messages],
            ensure_ascii=False,
        )
        now = datetime.now(UTC)
        with self._begin() as db:
            record = db.get(SessionRecord, session_id)
            if record is None:
                db.add(
                    SessionRecord(
                        id=session_id,
                        created_at=now,
                        updated_at=now,
                        messages_json=payload,
                    )
                )
            else:
                record.messages_json = payload
                record.updated_at = now
            db.commit()

    def _begin(self) -> Session:
        """Return a SQLAlchemy session context manager."""
        return self._session_factory()


def _ensure_sqlite_parent_dir(database_url: str) -> None:
    """Create parent directories for file-based SQLite databases."""
    db_path = _sqlite_db_path(database_url)
    if db_path is None:
        return
    db_path.parent.mkdir(parents=True, exist_ok=True)


def _sqlite_db_path(database_url: str) -> Path | None:
    """Extract the filesystem path from a SQLite SQLAlchemy URL."""
    if not database_url.startswith("sqlite:"):
        return None
    if ":memory:" in database_url:
        return None
    if database_url.startswith("sqlite:////"):
        return Path(database_url.removeprefix("sqlite://"))
    if database_url.startswith("sqlite:///"):
        return Path(database_url.removeprefix("sqlite:///"))
    return None


def _message_to_dict(message: ChatMessage) -> dict[str, object]:
    """Serialize a ChatMessage to JSON-compatible dict."""
    return {
        "role": message.role,
        "content": message.content,
        "tool_call_id": message.tool_call_id,
        "name": message.name,
        "reasoning_content": message.reasoning_content,
        "tool_calls": [
            {"id": call.id, "name": call.name, "arguments": call.arguments}
            for call in message.tool_calls
        ],
    }


def _dict_to_message(data: dict[str, object]) -> ChatMessage:
    """Deserialize a ChatMessage from JSON-compatible dict."""
    from hiz_agent.llm.types import ToolCall

    tool_calls_raw = data.get("tool_calls", [])
    tool_calls: list[ToolCall] = []
    if isinstance(tool_calls_raw, list):
        for item in tool_calls_raw:
            if isinstance(item, dict):
                tool_calls.append(
                    ToolCall(
                        id=str(item.get("id", "")),
                        name=str(item.get("name", "")),
                        arguments=str(item.get("arguments", "{}")),
                    )
                )
    return ChatMessage(
        role=str(data.get("role", "user")),  # type: ignore[arg-type]
        content=data.get("content") if data.get("content") is not None else None,
        tool_call_id=data.get("tool_call_id") if data.get("tool_call_id") is not None else None,
        name=data.get("name") if data.get("name") is not None else None,
        reasoning_content=(
            data.get("reasoning_content") if data.get("reasoning_content") is not None else None
        ),
        tool_calls=tool_calls,
    )
