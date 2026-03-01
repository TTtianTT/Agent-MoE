"""
Reflexion Expert for Agent-MoE.

Implements self-reflection and iterative improvement.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from agent_moe.core.types import AgentState, ExpertConfig, ExpertOutput, ExpertType
from agent_moe.experts.base import BaseExpert, ExpertRegistry
from agent_moe.tools.llm_client import LLMClient, Message

logger = logging.getLogger(__name__)


INITIAL_ATTEMPT_PROMPT = """Solve the following problem carefully.

{context}

Provide your solution:"""


REFLECTION_PROMPT = """Review your previous attempt and identify any errors or improvements.

Problem: {query}

Your previous answer:
{previous_answer}

Your previous reasoning:
{previous_reasoning}

Reflect on this attempt:
1. What might be wrong with this answer?
2. What did you miss or overlook?
3. How can you improve?

Reflection:"""


REFINEMENT_PROMPT = """Based on your reflection, provide an improved solution.

Problem: {query}

Your previous answer:
{previous_answer}

Your reflection:
{reflection}

Provide your improved solution:

IMPROVED ANSWER:"""


@ExpertRegistry.register(ExpertType.REFLEXION)
class ReflexionExpert(BaseExpert):
    """Reflexion expert for self-improving reasoning.

    Generates an initial attempt, reflects on potential errors,
    and refines the answer. Effective for problems where
    initial answers are often incorrect.
    """

    expert_type = ExpertType.REFLEXION

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        config: Optional[ExpertConfig] = None,
        num_iterations: int = 2,
        temperature: float = 0.7,
    ):
        """Initialize the Reflexion expert.

        Args:
            llm_client: LLM client for generation
            config: Expert configuration
            num_iterations: Number of reflection iterations
            temperature: Sampling temperature
        """
        super().__init__(llm_client=llm_client, config=config)
        self.num_iterations = num_iterations
        self.temperature = temperature

    def _initial_attempt(self, state: AgentState) -> tuple[str, str]:
        """Generate initial solution attempt.

        Args:
            state: Agent state

        Returns:
            Tuple of (answer, reasoning)
        """
        context = self._create_context(state)
        prompt = INITIAL_ATTEMPT_PROMPT.format(context=context)

        response = self.llm_client.chat(
            messages=[Message(role="user", content=prompt)],
            temperature=self.temperature,
            max_tokens=1024,
        )

        content = response.content

        # Try to extract answer if formatted
        if "ANSWER:" in content.upper():
            parts = content.upper().split("ANSWER:", 1)
            reasoning = parts[0]
            answer = content[len(parts[0]) + 7:].strip()
            return answer, reasoning

        return content, content

    def _reflect(
        self,
        query: str,
        previous_answer: str,
        previous_reasoning: str,
    ) -> str:
        """Generate reflection on previous attempt.

        Args:
            query: Original query
            previous_answer: Previous answer
            previous_reasoning: Previous reasoning

        Returns:
            Reflection text
        """
        prompt = REFLECTION_PROMPT.format(
            query=query,
            previous_answer=previous_answer,
            previous_reasoning=previous_reasoning[:500],
        )

        response = self.llm_client.chat(
            messages=[Message(role="user", content=prompt)],
            temperature=self.temperature * 0.8,
            max_tokens=512,
        )

        return response.content

    def _refine(
        self,
        query: str,
        previous_answer: str,
        reflection: str,
    ) -> str:
        """Generate refined answer based on reflection.

        Args:
            query: Original query
            previous_answer: Previous answer
            reflection: Reflection on previous attempt

        Returns:
            Refined answer
        """
        prompt = REFINEMENT_PROMPT.format(
            query=query,
            previous_answer=previous_answer,
            reflection=reflection,
        )

        response = self.llm_client.chat(
            messages=[Message(role="user", content=prompt)],
            temperature=self.temperature * 0.9,
            max_tokens=1024,
        )

        content = response.content
        if "IMPROVED ANSWER:" in content:
            content = content.split("IMPROVED ANSWER:", 1)[1].strip()

        return content

    def generate(self, state: AgentState) -> ExpertOutput:
        """Generate a response using reflexion.

        Args:
            state: Current agent state

        Returns:
            ExpertOutput with refined answer
        """
        start_time = time.time()
        total_tokens = 0
        total_cost = 0.0

        try:
            # Initial attempt
            current_answer, reasoning = self._initial_attempt(state)

            reflections: list[str] = []

            # Reflection and refinement iterations
            for iteration in range(self.num_iterations):
                # Reflect
                reflection = self._reflect(state.query, current_answer, reasoning)
                reflections.append(f"Iteration {iteration + 1}: {reflection[:200]}...")

                # Refine
                current_answer = self._refine(state.query, current_answer, reflection)
                reasoning = f"{reasoning}\n\nAfter reflection:\n{reflection}"

            # Build scratchpad
            scratchpad = f"""Initial reasoning:
{reasoning[:500]}...

Reflections:
{chr(10).join(reflections)}

Final answer after {self.num_iterations} iterations of reflection."""

            return ExpertOutput(
                final_answer=current_answer,
                scratchpad=scratchpad,
                tool_calls=[],
                observations=[
                    f"Performed {self.num_iterations} reflection iterations",
                ],
                metadata=self._track_metadata(
                    start_time=start_time,
                    token_count=total_tokens,
                    estimated_cost=total_cost,
                ),
            )

        except Exception as e:
            logger.error(f"Reflexion generation failed: {e}")
            return ExpertOutput(
                final_answer="",
                error=f"Reflexion generation failed: {e}",
                metadata=self._track_metadata(start_time),
            )
