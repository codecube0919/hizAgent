"""Tests for the ReAct agent loop."""

from hiz_agent.agent.loop import AgentLoop
from hiz_agent.llm.types import LLMResponse, ToolCall
from hiz_agent.tools.builtin import build_default_registry


class FakeLLM:
    """Deterministic LLM stub for agent loop tests."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self.responses = responses
        self.calls = 0

    def chat(self, messages, tools=None) -> LLMResponse:  # noqa: ANN001
        response = self.responses[self.calls]
        self.calls += 1
        return response


def test_agent_loop_executes_tools_then_returns_answer() -> None:
    """Agent should call tools and finish with a final answer."""
    llm = FakeLLM(
        [
            LLMResponse(
                content=None,
                tool_calls=[
                    ToolCall(id="call_1", name="get_current_time", arguments="{}"),
                    ToolCall(id="call_2", name="calculator", arguments='{"expression":"123*456"}'),
                ],
            ),
            LLMResponse(content="Time fetched and product is 56088."),
        ]
    )
    agent = AgentLoop(llm=llm, tools=build_default_registry(), max_steps=5, system_prompt="test")
    result = agent.run("现在几点？再帮我算 123*456")

    assert result.answer == "Time fetched and product is 56088."
    assert len(result.steps) == 1
    assert llm.calls == 2
    assert any(message.role == "tool" for message in result.messages)


def test_agent_loop_respects_max_steps() -> None:
    """Agent should stop when max steps is reached."""
    llm = FakeLLM(
        [
            LLMResponse(
                content=None,
                tool_calls=[
                    ToolCall(id="call_1", name="calculator", arguments='{"expression":"1+1"}')
                ],
            )
        ]
        * 3
    )
    agent = AgentLoop(llm=llm, tools=build_default_registry(), max_steps=2, system_prompt="test")
    result = agent.run("keep calculating")

    assert "maximum agent steps" in result.answer.lower()
    assert len(result.steps) == 2
