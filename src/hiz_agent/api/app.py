"""FastAPI application exposing the agent over HTTP."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from hiz_agent.agent.loop import AgentLoop, build_agent_from_settings
from hiz_agent.config import Settings, get_settings
from hiz_agent.llm.types import ChatMessage
from hiz_agent.logging_config import log_event, set_trace_id, setup_logging
from hiz_agent.memory.vector import VectorMemory
from hiz_agent.session.store import SessionStore
from hiz_agent.tools.builtin import build_default_registry
from hiz_agent.tools.registry import ToolDefinition, ToolRegistry

logger = __import__("logging").getLogger(__name__)


class ChatRequest(BaseModel):
    """Incoming chat request payload."""

    message: str = Field(min_length=1)
    session_id: str | None = None


class ChatResponse(BaseModel):
    """Chat response payload."""

    session_id: str
    answer: str
    steps: int


class IngestRequest(BaseModel):
    """Knowledge ingestion payload."""

    texts: list[str] = Field(min_length=1)
    source: str = "api"


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI app."""
    config = settings or get_settings()
    setup_logging(config.log_level)

    app = FastAPI(title="hizAgent", version="0.1.0")
    session_store = SessionStore(config.database_url)
    memory = VectorMemory(config.chroma_persist_dir)

    def build_registry() -> ToolRegistry:
        """Build registry including knowledge search tool."""
        registry = build_default_registry(config)

        def search_knowledge(query: str, top_k: int = 3) -> str:
            return memory.format_context(query, top_k=top_k)

        registry.register(
            ToolDefinition(
                name="search_knowledge",
                description="Search the long-term knowledge base for relevant information.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query."},
                        "top_k": {
                            "type": "integer",
                            "description": "Number of results to return.",
                            "default": 3,
                        },
                    },
                    "required": ["query"],
                },
                handler=search_knowledge,
            )
        )
        return registry

    def build_agent() -> AgentLoop:
        """Create an agent loop with configured dependencies."""
        agent = build_agent_from_settings(config)
        agent.tools = build_registry()
        return agent

    @app.get("/health")
    def health() -> dict[str, str]:
        """Health check endpoint."""
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        """Run the agent for a user message."""
        trace_id = set_trace_id()
        if not config.openai_api_key:
            raise HTTPException(status_code=500, detail="OPENAI_API_KEY is not configured")

        session_id = request.session_id or session_store.create_session()
        history = session_store.get_messages(session_id)
        user_history = [message for message in history if message.role in {"user", "assistant"}]

        log_event(logger, "chat_request", session_id=session_id, user_message=request.message)
        agent = build_agent()
        result = agent.run(request.message, history=user_history)

        session_store.save_messages(
            session_id,
            user_history
            + [
                ChatMessage(role="user", content=request.message),
                ChatMessage(role="assistant", content=result.answer),
            ],
        )
        log_event(
            logger,
            "chat_response",
            session_id=session_id,
            trace_id=trace_id,
            steps=len(result.steps),
        )
        return ChatResponse(session_id=session_id, answer=result.answer, steps=len(result.steps))

    @app.post("/memory/ingest")
    def ingest(request: IngestRequest) -> dict[str, Any]:
        """Ingest texts into vector memory."""
        memory.add_texts(request.texts, source=request.source)
        return {"ingested": len(request.texts), "source": request.source}

    @app.get("/memory/search")
    def search(query: str, top_k: int = 3) -> dict[str, Any]:
        """Search vector memory directly."""
        chunks = memory.search(query, top_k=top_k)
        return {
            "query": query,
            "results": [
                {
                    "id": chunk.id,
                    "text": chunk.text,
                    "score": chunk.score,
                    "metadata": chunk.metadata,
                }
                for chunk in chunks
            ],
        }

    return app

app = create_app()
