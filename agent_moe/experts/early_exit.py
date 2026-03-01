"""
Early Exit Expert for Agent-MoE.

Provides quick, direct answers for simple questions.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from agent_moe.core.types import AgentState, ExpertConfig, ExpertOutput, ExpertType
from agent_moe.experts.base import BaseExpert, ExpertRegistry
from agent_moe.tools.llm_client import LLMClient, Message

logger = logging.getLogger(__name__)


EARLY_EXIT_SYSTEM_PROMPT = """You are a concise answering expert. Provide direct, accurate answers without unnecessary elaboration.

Guidelines:
- Give the answer directly
- Be concise but complete
- For numerical answers, just give the number
- For yes/no questions, start with Yes or No
- Don't explain your reasoning unless necessary"""


EARLY_EXIT_PROMPT_TEMPLATE = """Question: {query}

{context}

Provide a direct, concise answer:"""


@ExpertRegistry.register(ExpertType.EARLY_EXIT)
class EarlyExitExpert(BaseExpert):
    """Early exit expert for quick, direct answers.

    Optimized for simple questions that don't require complex
    reasoning. Provides fast responses with minimal overhead.
    """

    expert_type = ExpertType.EARLY_EXIT

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        config: Optional[ExpertConfig] = None,
        temperature: float = 0.3,
        max_tokens: int = 256,
    ):
        """Initialize the early exit expert.

        Args:
            llm_client: LLM client for generation
            config: Expert configuration
            temperature: Sampling temperature (low for consistency)
            max_tokens: Maximum tokens (low for concise answers)
        """
        super().__init__(llm_client=llm_client, config=config)
        self.temperature = temperature
        self.max_tokens = max_tokens

    def generate(self, state: AgentState) -> ExpertOutput:
        """Generate a quick, direct answer.

        Args:
            state: Current agent state

        Returns:
            ExpertOutput with concise answer
        """
        start_time = time.time()

        # Build minimal context
        context_parts = []
        if state.memory.summary:
            context_parts.append(f"Context: {state.memory.summary[:200]}")
        if state.memory.items:
            for item in state.memory.items[:2]:
                context_parts.append(f"- {item.content[:100]}")

        context = "\n".join(context_parts) if context_parts else ""

        prompt = EARLY_EXIT_PROMPT_TEMPLATE.format(
            query=state.query,
            context=context,
        )

        try:
            response = self.llm_client.chat(
                messages=[
                    Message(role="system", content=EARLY_EXIT_SYSTEM_PROMPT),
                    Message(role="user", content=prompt),
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            final_answer = response.content.strip()

            # Mark metadata with early exit bonus info
            metadata = self._track_metadata(
                start_time=start_time,
                token_count=response.total_tokens,
                estimated_cost=response.estimated_cost,
                model=response.model,
            )
            metadata["early_exit"] = True
            metadata["response_length"] = len(final_answer)

            return ExpertOutput(
                final_answer=final_answer,
                scratchpad=None,  # No scratchpad for early exit
                tool_calls=[],
                observations=["Early exit: direct answer provided"],
                metadata=metadata,
            )

        except Exception as e:
            logger.error(f"Early exit generation failed: {e}")
            return ExpertOutput(
                final_answer="",
                error=f"Early exit generation failed: {e}",
                metadata=self._track_metadata(start_time),
            )

    def is_suitable(self, state: AgentState) -> float:
        """Estimate suitability of early exit for this query.

        Returns a score indicating how suitable early exit is.
        Higher = more suitable for early exit.

        Args:
            state: Agent state

        Returns:
            Suitability score (0.0 to 1.0)
        """
        query = state.query.lower()

        # Simple heuristics for early exit suitability
        score = 0.5

        # Short queries more suitable
        if len(query) < 50:
            score += 0.2
        elif len(query) > 200:
            score -= 0.2

        # Factual questions more suitable
        factual_markers = ["what is", "who is", "when", "where", "how many", "how much"]
        if any(marker in query for marker in factual_markers):
            score += 0.15

        # Complex reasoning markers less suitable
        complex_markers = ["explain", "analyze", "compare", "discuss", "evaluate", "step by step"]
        if any(marker in query for marker in complex_markers):
            score -= 0.25

        # Math problems less suitable
        if any(c in query for c in ["+", "-", "*", "/", "=", "calculate"]):
            score -= 0.1

        return max(0.0, min(1.0, score))
