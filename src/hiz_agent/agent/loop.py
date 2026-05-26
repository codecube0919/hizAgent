"""ReAct-style agent orchestration loop."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from hiz_agent.agent.prompts import load_system_prompt
from hiz_agent.llm.gateway import OpenAIGateway
from hiz_agent.llm.types import ChatMessage, LLMGateway, LLMResponse
from hiz_agent.logging_config import log_event, set_trace_id
from hiz_agent.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


@dataclass
class AgentStep:
    """One iteration of the agent loop."""

    step: int
    response: LLMResponse
    tool_results: list[dict[str, str]] = field(default_factory=list)


@dataclass
class AgentResult:
    """Final output of an agent run."""

    answer: str
    messages: list[ChatMessage]
    steps: list[AgentStep]
    trace_id: str


class AgentLoop:
    """Drive the perceive-plan-act-observe cycle."""

    def __init__(
        self,
        llm: LLMGateway,
        tools: ToolRegistry,
        max_steps: int = 10,
        system_prompt: str | None = None,
    ) -> None:
        """Initialize the agent loop."""
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps
        self.system_prompt = system_prompt or load_system_prompt()

    def run(self, user_input: str, history: list[ChatMessage] | None = None) -> AgentResult:
        """Execute the agent loop until completion or step limit."""
        messages = self._build_messages(user_input, history)
        steps: list[AgentStep] = []
        trace_id = set_trace_id()

        for step in range(1, self.max_steps + 1):
            log_event(logger, "agent_step_start", step=step)
            response = self.llm.chat(messages, tools=self.tools.openai_tools())
            step_record = AgentStep(step=step, response=response)

            if response.has_tool_calls:
                assistant_message = ChatMessage(
                    role="assistant",
                    content=response.content,
                    tool_calls=response.tool_calls,
                    reasoning_content=response.reasoning_content,
                )
                messages.append(assistant_message)

                for call in response.tool_calls:
                    result = self.tools.execute(call.name, call.arguments)
                    step_record.tool_results.append({"name": call.name, "result": result})
                    messages.append(
                        ChatMessage(
                            role="tool",
                            content=result,
                            tool_call_id=call.id,
                            name=call.name,
                        )
                    )
                    log_event(
                        logger,
                        "tool_executed",
                        step=step,
                        tool=call.name,
                        result_preview=result[:200],
                    )
                steps.append(step_record)
                continue

            answer = response.content or "I could not produce a final answer."
            log_event(logger, "agent_completed", step=step, answer_preview=answer[:200])
            return AgentResult(answer=answer, messages=messages, steps=steps, trace_id=trace_id)

        fallback = "Reached maximum agent steps without a final answer."
        log_event(logger, "agent_max_steps_reached", max_steps=self.max_steps)
        return AgentResult(answer=fallback, messages=messages, steps=steps, trace_id=trace_id)

    def _build_messages(
        self,
        user_input: str,
        history: list[ChatMessage] | None,
    ) -> list[ChatMessage]:
        """Construct the initial message list for a run."""
        messages: list[ChatMessage] = [ChatMessage(role="system", content=self.system_prompt)]
        if history:
            messages.extend(history)
        messages.append(ChatMessage(role="user", content=user_input))
        return messages


def build_agent_from_settings(settings: Any) -> AgentLoop:
    """Factory helper to construct an AgentLoop from settings."""
    llm = OpenAIGateway(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        model=settings.openai_model,
        trust_env_proxy=settings.trust_env_proxy,
    )
    from hiz_agent.tools.builtin import build_default_registry

    registry = build_default_registry(settings)
    return AgentLoop(llm=llm, tools=registry, max_steps=settings.max_agent_steps)
