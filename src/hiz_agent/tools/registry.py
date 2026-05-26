"""Tool registry and execution."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from hiz_agent.llm.gateway import parse_tool_arguments


@dataclass
class ToolDefinition:
    """Metadata and handler for a callable tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., str]

    def to_openai_tool(self) -> dict[str, Any]:
        """Export tool schema for function calling."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Registry that stores and executes tools."""

    def __init__(self) -> None:
        """Initialize an empty registry."""
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        """Register a tool definition."""
        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition | None:
        """Return a tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> list[ToolDefinition]:
        """Return all registered tools."""
        return list(self._tools.values())

    def openai_tools(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible tool schemas."""
        return [tool.to_openai_tool() for tool in self.list_tools()]

    def execute(self, name: str, arguments: str | dict[str, Any]) -> str:
        """Execute a tool and return a string result."""
        tool = self.get(name)
        if tool is None:
            return json.dumps({"error": f"Unknown tool: {name}"}, ensure_ascii=False)

        if isinstance(arguments, str):
            try:
                parsed = parse_tool_arguments(arguments)
            except ValueError as exc:
                return json.dumps({"error": str(exc)}, ensure_ascii=False)
        else:
            parsed = arguments

        try:
            result = tool.handler(**parsed)
        except TypeError as exc:
            return json.dumps({"error": f"Invalid arguments for {name}: {exc}"}, ensure_ascii=False)
        except Exception as exc:  # noqa: BLE001 - tool boundary
            return json.dumps({"error": f"Tool {name} failed: {exc}"}, ensure_ascii=False)

        if not isinstance(result, str):
            return json.dumps(result, ensure_ascii=False)
        return result
