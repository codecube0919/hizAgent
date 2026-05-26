"""Built-in tools available to the agent."""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from hiz_agent.config import Settings
from hiz_agent.tools.registry import ToolDefinition, ToolRegistry

_SAFE_OPERATORS: dict[type[ast.operator], Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float | int:
    """Evaluate a restricted arithmetic AST node."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPERATORS:
        return _SAFE_OPERATORS[type(node.op)](_safe_eval(node.operand))  # type: ignore[arg-type]
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPERATORS:
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        return _SAFE_OPERATORS[type(node.op)](left, right)  # type: ignore[arg-type]
    raise ValueError("Unsupported expression")


def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression safely."""
    tree = ast.parse(expression, mode="eval")
    result = _safe_eval(tree)
    return str(result)


def get_current_time(timezone: str = "UTC") -> str:
    """Return the current time in ISO format."""
    _ = timezone  # reserved for future timezone support
    return datetime.now(UTC).isoformat()


def read_file(path: str, max_chars: int = 8000) -> str:
    """Read a text file from an allowed workspace-relative path."""
    file_path = Path(path).expanduser().resolve()
    if not file_path.exists():
        return f"Error: file not found: {path}"
    if not file_path.is_file():
        return f"Error: not a file: {path}"
    content = file_path.read_text(encoding="utf-8")
    if len(content) > max_chars:
        return content[:max_chars] + "\n...[truncated]"
    return content


def web_fetch(url: str, allowed_domains: str) -> str:
    """Fetch text content from an allowed HTTP(S) URL."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return "Error: only http/https URLs are supported"
    hostname = parsed.hostname or ""
    allowed = {item.strip() for item in allowed_domains.split(",") if item.strip()}
    if hostname not in allowed:
        return f"Error: domain not allowed: {hostname}"
    try:
        response = httpx.get(url, timeout=10.0, follow_redirects=True)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        return f"Error fetching URL: {exc}"
    text = response.text
    if len(text) > 8000:
        return text[:8000] + "\n...[truncated]"
    return text


def build_default_registry(settings: Settings | None = None) -> ToolRegistry:
    """Create a registry with built-in tools."""
    config = settings or Settings()
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            name="calculator",
            description="Evaluate a basic arithmetic expression, e.g. '(123 * 456) / 2'.",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": (
                            "Arithmetic expression using + - * / // % ** and parentheses."
                        ),
                    }
                },
                "required": ["expression"],
            },
            handler=calculator,
        )
    )
    registry.register(
        ToolDefinition(
            name="get_current_time",
            description="Get the current UTC time in ISO-8601 format.",
            parameters={
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "Timezone name. Currently only UTC is supported.",
                        "default": "UTC",
                    }
                },
            },
            handler=get_current_time,
        )
    )
    registry.register(
        ToolDefinition(
            name="read_file",
            description="Read a local text file by absolute or relative path.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file."},
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum characters to return.",
                        "default": 8000,
                    },
                },
                "required": ["path"],
            },
            handler=read_file,
        )
    )
    registry.register(
        ToolDefinition(
            name="web_fetch",
            description="Fetch readable text from an allowed HTTP(S) URL.",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "HTTP or HTTPS URL."},
                },
                "required": ["url"],
            },
            handler=lambda url: web_fetch(url, config.web_fetch_allowed_domains),
        )
    )
    return registry
