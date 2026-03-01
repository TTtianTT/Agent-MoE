"""
Chain-of-Thought (CoT) Expert for Agent-MoE.

Implements step-by-step reasoning to solve problems.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from agent_moe.core.types import AgentState, ExpertConfig, ExpertOutput, ExpertType
from agent_moe.experts.base import BaseExpert, ExpertRegistry
from agent_moe.tools.llm_client import LLMClient, Message

logger = logging.getLogger(__name__)


COT_SYSTEM_PROMPT = """You are a careful reasoning expert. Your task is to solve problems step by step.

For each problem:
1. Break down the problem into smaller steps
2. Work through each step carefully, showing your reasoning
3. Check your work for errors
4. Provide a clear final answer

Format your response as:
REASONING:
[Your step-by-step reasoning here]

ANSWER: [Your final answer]"""


COT_PROMPT_TEMPLATE = """Please solve the following problem step by step.

{context}

Remember to:
- Show all your reasoning steps
- Check your calculations
- Provide a clear final answer"""


@ExpertRegistry.register(ExpertType.COT)
class CoTExpert(BaseExpert):
    """Chain-of-Thought reasoning expert.

    Uses explicit step-by-step reasoning to solve problems,
    particularly effective for math, logic, and multi-step reasoning.
    """

    expert_type = ExpertType.COT

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        config: Optional[ExpertConfig] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ):
        """Initialize the CoT expert.

        Args:
            llm_client: LLM client for generation
            config: Expert configuration
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
        """
        super().__init__(llm_client=llm_client, config=config)
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, state: AgentState) -> ExpertOutput:
        """Generate a response using chain-of-thought reasoning.

        Args:
            state: Current agent state

        Returns:
            ExpertOutput with reasoning and final answer
        """
        start_time = time.time()

        # Build context
        context = self._create_context(state)
        prompt = COT_PROMPT_TEMPLATE.format(context=context)

        try:
            response = self.llm_client.chat(
                messages=[
                    Message(role="system", content=COT_SYSTEM_PROMPT),
                    Message(role="user", content=prompt),
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            content = response.content

            # Parse response
            reasoning = ""
            final_answer = content

            if "REASONING:" in content:
                parts = content.split("ANSWER:", 1)
                if len(parts) == 2:
                    reasoning = parts[0].replace("REASONING:", "").strip()
                    final_answer = parts[1].strip()
                else:
                    reasoning = content.replace("REASONING:", "").strip()
            elif "ANSWER:" in content:
                parts = content.split("ANSWER:", 1)
                reasoning = parts[0].strip()
                final_answer = parts[1].strip()

            return ExpertOutput(
                final_answer=final_answer,
                scratchpad=reasoning,
                tool_calls=[],
                observations=[],
                metadata=self._track_metadata(
                    start_time=start_time,
                    token_count=response.total_tokens,
                    estimated_cost=response.estimated_cost,
                    model=response.model,
                ),
            )

        except Exception as e:
            logger.error(f"CoT generation failed: {e}")
            return ExpertOutput(
                final_answer="",
                error=f"CoT generation failed: {e}",
                metadata=self._track_metadata(start_time),
            )
