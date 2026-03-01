"""
ReAct Expert for Agent-MoE.

Implements Reasoning + Acting: interleaved reasoning and tool use.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Optional

from agent_moe.core.types import (
    AgentState,
    ExpertConfig,
    ExpertOutput,
    ExpertType,
    ToolCall,
)
from agent_moe.experts.base import BaseExpert, ExpertRegistry
from agent_moe.tools.llm_client import LLMClient, Message
from agent_moe.tools.sandbox import SecureSandbox
from agent_moe.tools.search import WebSearchClient

logger = logging.getLogger(__name__)


REACT_SYSTEM_PROMPT = """You are a ReAct agent that solves problems through reasoning and action.

Available tools:
{tools_description}

At each step, you must output in this exact format:
Thought: [your reasoning about what to do next]
Action: [tool_name]
Action Input: [input to the tool]

After receiving an observation, continue reasoning until you have a final answer.
When you have the final answer, output:
Thought: [final reasoning]
Action: Finish
Action Input: [your final answer]

Important:
- Always reason before acting
- Use tools when needed to gather information
- Stop when you have enough information to answer"""


REACT_PROMPT_TEMPLATE = """Question: {query}

{context}

{trajectory}

Let's solve this step by step."""


@ExpertRegistry.register(ExpertType.REACT)
class ReActExpert(BaseExpert):
    """ReAct (Reasoning + Acting) expert.

    Interleaves reasoning with tool use to solve problems.
    Supports web search (disabled by default) and code execution.
    """

    expert_type = ExpertType.REACT

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        config: Optional[ExpertConfig] = None,
        sandbox: Optional[SecureSandbox] = None,
        search_client: Optional[WebSearchClient] = None,
        max_steps: int = 5,
    ):
        """Initialize the ReAct expert.

        Args:
            llm_client: LLM client for generation
            config: Expert configuration
            sandbox: Code execution sandbox
            search_client: Web search client
            max_steps: Maximum reasoning steps
        """
        super().__init__(llm_client=llm_client, config=config)

        self.sandbox = sandbox or SecureSandbox()
        self.search_client = search_client or WebSearchClient(
            enabled=config.web_search_enabled if config else False
        )
        self.max_steps = config.max_reasoning_steps if config else max_steps

    def _get_tools_description(self) -> str:
        """Get description of available tools."""
        tools = [
            "- search: Search the web for information. Input: search query",
            "- calculate: Execute Python code for calculations. Input: Python code",
            "- Finish: Provide the final answer. Input: your final answer",
        ]

        if not self.search_client.is_available():
            tools[0] = "- search: [DISABLED] Web search is not available"

        return "\n".join(tools)

    def _parse_action(self, response: str) -> tuple[str, str]:
        """Parse action and action input from response.

        Args:
            response: LLM response text

        Returns:
            Tuple of (action, action_input)
        """
        action = ""
        action_input = ""

        # Match Action: line
        action_match = re.search(r"Action:\s*(\w+)", response)
        if action_match:
            action = action_match.group(1).lower()

        # Match Action Input: line (can be multiline)
        input_match = re.search(
            r"Action Input:\s*(.+?)(?=\n(?:Thought:|Action:|$)|$)",
            response,
            re.DOTALL,
        )
        if input_match:
            action_input = input_match.group(1).strip()

        return action, action_input

    def _execute_action(
        self,
        action: str,
        action_input: str,
    ) -> tuple[str, Optional[ToolCall]]:
        """Execute an action and return observation.

        Args:
            action: Action to execute
            action_input: Input for the action

        Returns:
            Tuple of (observation, tool_call)
        """
        if action == "search":
            if not self.search_client.is_available():
                return "Web search is disabled.", None

            tool_call = ToolCall(tool_name="search", arguments={"query": action_input})
            result = self.search_client.search(action_input, num_results=3)

            if result.success:
                obs = result.get_snippets(max_results=3)
            else:
                obs = f"Search failed: {result.error}"

            return obs, tool_call

        elif action == "calculate":
            tool_call = ToolCall(tool_name="calculate", arguments={"code": action_input})
            result = self.sandbox.execute(action_input)

            if result.success:
                obs = f"Output: {result.output}" if result.output else "Code executed successfully (no output)"
            else:
                obs = f"Error: {result.error}"

            return obs, tool_call

        elif action == "finish":
            return "", None

        else:
            return f"Unknown action: {action}. Use search, calculate, or Finish.", None

    def generate(self, state: AgentState) -> ExpertOutput:
        """Generate a response using ReAct reasoning.

        Args:
            state: Current agent state

        Returns:
            ExpertOutput with reasoning trace and answer
        """
        start_time = time.time()
        total_tokens = 0
        total_cost = 0.0

        context = self._create_context(state)
        tools_desc = self._get_tools_description()

        trajectory: list[str] = []
        tool_calls: list[ToolCall] = []
        observations: list[str] = []

        final_answer = ""

        try:
            for step in range(self.max_steps):
                # Build prompt with trajectory
                trajectory_text = "\n".join(trajectory) if trajectory else ""

                prompt = REACT_PROMPT_TEMPLATE.format(
                    query=state.query,
                    context=context,
                    trajectory=trajectory_text,
                )

                response = self.llm_client.chat(
                    messages=[
                        Message(
                            role="system",
                            content=REACT_SYSTEM_PROMPT.format(tools_description=tools_desc),
                        ),
                        Message(role="user", content=prompt),
                    ],
                    temperature=0.7,
                    max_tokens=512,
                )

                total_tokens += response.total_tokens
                total_cost += response.estimated_cost

                # Parse action
                action, action_input = self._parse_action(response.content)

                # Add to trajectory
                trajectory.append(response.content)

                # Check for finish
                if action == "finish":
                    final_answer = action_input
                    break

                # Execute action
                observation, tool_call = self._execute_action(action, action_input)

                if tool_call:
                    tool_calls.append(tool_call)

                if observation:
                    observations.append(observation)
                    trajectory.append(f"Observation: {observation}")

            # If no explicit finish, extract answer from last response
            if not final_answer and trajectory:
                final_answer = trajectory[-1]

            return ExpertOutput(
                final_answer=final_answer,
                scratchpad="\n".join(trajectory),
                tool_calls=tool_calls,
                observations=observations,
                metadata=self._track_metadata(
                    start_time=start_time,
                    token_count=total_tokens,
                    estimated_cost=total_cost,
                ),
            )

        except Exception as e:
            logger.error(f"ReAct generation failed: {e}")
            return ExpertOutput(
                final_answer="",
                scratchpad="\n".join(trajectory),
                tool_calls=tool_calls,
                observations=observations,
                error=f"ReAct generation failed: {e}",
                metadata=self._track_metadata(start_time),
            )
