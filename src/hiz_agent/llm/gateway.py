"""OpenAI-compatible LLM gateway implementation."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

from openai import AsyncOpenAI, OpenAI

from hiz_agent.llm.http_client import build_http_clients
from hiz_agent.llm.types import ChatMessage, LLMResponse, StreamChunk, ToolCall


class OpenAIGateway:
    """Gateway that talks to OpenAI or any compatible API."""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        trust_env_proxy: bool = True,
    ) -> None:
        """Initialize sync and async OpenAI clients."""
        self.model = model
        http_client, async_http_client = build_http_clients(trust_env=trust_env_proxy)
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            http_client=http_client,
        )
        self._async_client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            http_client=async_http_client,
        )

    def chat(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Execute a chat completion request."""
        kwargs = self._build_kwargs(messages, tools)
        response = self._client.chat.completions.create(**kwargs)
        return self._normalize_response(response)

    def stream_chat(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> Iterator[StreamChunk]:
        """Stream assistant text from the model."""
        kwargs = self._build_kwargs(messages, tools)
        kwargs["stream"] = True
        stream = self._client.chat.completions.create(**kwargs)
        for chunk in stream:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            delta = choice.delta.content or ""
            yield StreamChunk(content=delta, finish_reason=choice.finish_reason)

    async def achat(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        """Execute an async chat completion request."""
        kwargs = self._build_kwargs(messages, tools)
        response = await self._async_client.chat.completions.create(**kwargs)
        return self._normalize_response(response)

    async def astream_chat(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Stream assistant text asynchronously."""
        kwargs = self._build_kwargs(messages, tools)
        kwargs["stream"] = True
        stream = await self._async_client.chat.completions.create(**kwargs)
        async for chunk in stream:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            delta = choice.delta.content or ""
            yield StreamChunk(content=delta, finish_reason=choice.finish_reason)

    def _build_kwargs(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        """Build request kwargs for the OpenAI SDK."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [message.to_api_dict() for message in messages],
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        return kwargs

    def _normalize_response(self, response: Any) -> LLMResponse:
        """Convert SDK response objects into LLMResponse."""
        choice = response.choices[0]
        message = choice.message
        tool_calls: list[ToolCall] = []
        if message.tool_calls:
            for call in message.tool_calls:
                tool_calls.append(
                    ToolCall(
                        id=call.id,
                        name=call.function.name,
                        arguments=call.function.arguments or "{}",
                    )
                )
        usage: dict[str, int] = {}
        if response.usage is not None:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens or 0,
                "completion_tokens": response.usage.completion_tokens or 0,
                "total_tokens": response.usage.total_tokens or 0,
            }
        return LLMResponse(
            content=message.content,
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason,
            usage=usage,
            reasoning_content=_extract_reasoning_content(message),
        )


def _extract_reasoning_content(message: Any) -> str | None:
    """Extract provider-specific reasoning content when present."""
    reasoning = getattr(message, "reasoning_content", None)
    if isinstance(reasoning, str) and reasoning:
        return reasoning
    model_extra = getattr(message, "model_extra", None)
    if isinstance(model_extra, dict):
        extra_reasoning = model_extra.get("reasoning_content")
        if isinstance(extra_reasoning, str) and extra_reasoning:
            return extra_reasoning
    return None


def parse_tool_arguments(arguments: str) -> dict[str, Any]:
    """Parse JSON tool arguments safely."""
    if not arguments:
        return {}
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid tool arguments JSON: {arguments}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Tool arguments must be a JSON object")
    return parsed
