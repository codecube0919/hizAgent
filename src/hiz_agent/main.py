"""CLI entry point for hizAgent."""

from __future__ import annotations

import argparse
import sys

from hiz_agent.agent.loop import build_agent_from_settings
from hiz_agent.config import get_settings
from hiz_agent.logging_config import set_trace_id, setup_logging
from hiz_agent.memory.vector import VectorMemory
from hiz_agent.tools.builtin import build_default_registry
from hiz_agent.tools.registry import ToolDefinition


def _build_cli_agent():
    """Build an agent configured for CLI usage including knowledge search."""
    settings = get_settings()
    agent = build_agent_from_settings(settings)
    memory = VectorMemory(settings.chroma_persist_dir)
    registry = build_default_registry(settings)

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
    agent.tools = registry
    return agent, memory, settings


def run_chat(message: str) -> int:
    """Run a single chat turn from the CLI."""
    settings = get_settings()
    if not settings.openai_api_key:
        print("Error: OPENAI_API_KEY is not set. Copy .env.example to .env and configure it.")
        return 1

    set_trace_id()
    agent, _, _ = _build_cli_agent()
    result = agent.run(message)
    print(result.answer)
    return 0


def run_interactive() -> int:
    """Run an interactive REPL."""
    settings = get_settings()
    if not settings.openai_api_key:
        print("Error: OPENAI_API_KEY is not set. Copy .env.example to .env and configure it.")
        return 1

    print("hizAgent interactive mode. Type 'exit' to quit.")
    agent, _, _ = _build_cli_agent()
    while True:
        try:
            user_input = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return 0
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Bye.")
            return 0
        set_trace_id()
        result = agent.run(user_input)
        print(f"\nAgent> {result.answer}")


def run_ingest(file_path: str, source: str) -> int:
    """Ingest a local text file into vector memory."""
    from pathlib import Path

    settings = get_settings()
    memory = VectorMemory(settings.chroma_persist_dir)
    text = Path(file_path).read_text(encoding="utf-8")
    chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]
    memory.add_texts(chunks, source=source or file_path)
    print(f"Ingested {len(chunks)} chunks from {file_path}")
    return 0


def run_api(host: str, port: int) -> int:
    """Start the FastAPI server."""
    import uvicorn

    uvicorn.run("hiz_agent.api.app:app", host=host, port=port, reload=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(description="hizAgent - minimal AI agent framework")
    subparsers = parser.add_subparsers(dest="command")

    chat_parser = subparsers.add_parser("chat", help="Run a single prompt")
    chat_parser.add_argument("message", help="User message")

    subparsers.add_parser("interactive", help="Start interactive chat")

    ingest_parser = subparsers.add_parser("ingest", help="Ingest a text file into memory")
    ingest_parser.add_argument("file", help="Path to a text/markdown file")
    ingest_parser.add_argument("--source", default="", help="Optional source label")

    api_parser = subparsers.add_parser("serve", help="Start HTTP API server")
    api_parser.add_argument("--host", default="127.0.0.1")
    api_parser.add_argument("--port", type=int, default=8000)

    return parser


def main() -> None:
    """CLI main entrypoint."""
    setup_logging(get_settings().log_level)
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "chat":
        sys.exit(run_chat(args.message))
    if args.command == "interactive":
        sys.exit(run_interactive())
    if args.command == "ingest":
        sys.exit(run_ingest(args.file, args.source))
    if args.command == "serve":
        sys.exit(run_api(args.host, args.port))

    parser.print_help()
    sys.exit(1)


if __name__ == "__main__":
    main()
