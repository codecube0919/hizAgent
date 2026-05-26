"""Tests for DeepSeek-style reasoning content roundtrip."""

from hiz_agent.llm.types import ChatMessage, ToolCall


def test_chat_message_includes_reasoning_content_in_api_payload() -> None:
    """Assistant messages should pass reasoning_content back to the provider."""
    message = ChatMessage(
        role="assistant",
        content="",
        reasoning_content="I should call the calculator next.",
        tool_calls=[ToolCall(id="call_1", name="calculator", arguments='{"expression":"1+1"}')],
    )

    payload = message.to_api_dict()

    assert payload["reasoning_content"] == "I should call the calculator next."
    assert payload["tool_calls"][0]["function"]["name"] == "calculator"
