"""
Debate Expert for Agent-MoE.

Implements multi-perspective debate reasoning with self-criticism.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from agent_moe.core.types import AgentState, ExpertConfig, ExpertOutput, ExpertType
from agent_moe.experts.base import BaseExpert, ExpertRegistry
from agent_moe.tools.llm_client import LLMClient, Message

logger = logging.getLogger(__name__)


DEBATE_INITIAL_PROMPT = """You are Expert {role}. Analyze this problem from your perspective and provide your answer.

{context}

Provide your analysis and answer:"""


DEBATE_CRITIQUE_PROMPT = """You are a critical reviewer. Examine this answer and identify any flaws or improvements.

Question: {query}

Answer to critique:
{answer}

Provide your critique, identifying:
1. Any errors in reasoning
2. Missing considerations
3. Potential improvements"""


DEBATE_SYNTHESIS_PROMPT = """You are a synthesis expert. Given multiple perspectives on a problem, synthesize the best answer.

Question: {query}

Perspective 1:
{perspective1}

Critique of Perspective 1:
{critique1}

Perspective 2:
{perspective2}

Critique of Perspective 2:
{critique2}

Synthesize the best answer, incorporating valid critiques and avoiding identified errors.

FINAL ANSWER:"""


@ExpertRegistry.register(ExpertType.DEBATE)
class DebateExpert(BaseExpert):
    """Multi-perspective debate expert.

    Generates multiple perspectives on a problem, critiques each,
    and synthesizes a final answer. Effective for complex problems
    with multiple valid approaches.
    """

    expert_type = ExpertType.DEBATE

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        config: Optional[ExpertConfig] = None,
        num_rounds: int = 2,
        temperature: float = 0.8,
    ):
        """Initialize the debate expert.

        Args:
            llm_client: LLM client for generation
            config: Expert configuration
            num_rounds: Number of debate rounds
            temperature: Sampling temperature
        """
        super().__init__(llm_client=llm_client, config=config)
        self.num_rounds = config.debate_num_rounds if config else num_rounds
        self.temperature = temperature

    def _generate_perspective(
        self,
        state: AgentState,
        role: str,
    ) -> str:
        """Generate a perspective from a specific role.

        Args:
            state: Agent state
            role: Role identifier (e.g., "A", "B")

        Returns:
            Perspective text
        """
        context = self._create_context(state)
        prompt = DEBATE_INITIAL_PROMPT.format(role=role, context=context)

        response = self.llm_client.chat(
            messages=[Message(role="user", content=prompt)],
            temperature=self.temperature,
            max_tokens=1024,
        )

        return response.content

    def _generate_critique(
        self,
        query: str,
        answer: str,
    ) -> str:
        """Generate a critique of an answer.

        Args:
            query: Original query
            answer: Answer to critique

        Returns:
            Critique text
        """
        prompt = DEBATE_CRITIQUE_PROMPT.format(query=query, answer=answer)

        response = self.llm_client.chat(
            messages=[Message(role="user", content=prompt)],
            temperature=self.temperature * 0.8,  # Slightly lower for critique
            max_tokens=512,
        )

        return response.content

    def _synthesize(
        self,
        query: str,
        perspective1: str,
        critique1: str,
        perspective2: str,
        critique2: str,
    ) -> str:
        """Synthesize final answer from perspectives and critiques.

        Args:
            query: Original query
            perspective1: First perspective
            critique1: Critique of first perspective
            perspective2: Second perspective
            critique2: Critique of second perspective

        Returns:
            Synthesized answer
        """
        prompt = DEBATE_SYNTHESIS_PROMPT.format(
            query=query,
            perspective1=perspective1,
            critique1=critique1,
            perspective2=perspective2,
            critique2=critique2,
        )

        response = self.llm_client.chat(
            messages=[Message(role="user", content=prompt)],
            temperature=self.temperature * 0.7,  # Lower for synthesis
            max_tokens=1024,
        )

        return response.content

    def generate(self, state: AgentState) -> ExpertOutput:
        """Generate a response using debate reasoning.

        Args:
            state: Current agent state

        Returns:
            ExpertOutput with debated answer
        """
        start_time = time.time()
        total_tokens = 0
        total_cost = 0.0

        try:
            # Generate two perspectives
            perspective1 = self._generate_perspective(state, "A")
            perspective2 = self._generate_perspective(state, "B")

            # Generate critiques
            critique1 = self._generate_critique(state.query, perspective1)
            critique2 = self._generate_critique(state.query, perspective2)

            # Synthesize
            synthesis = self._synthesize(
                state.query,
                perspective1,
                critique1,
                perspective2,
                critique2,
            )

            # Extract final answer
            final_answer = synthesis
            if "FINAL ANSWER:" in synthesis:
                final_answer = synthesis.split("FINAL ANSWER:", 1)[1].strip()

            # Build scratchpad with debate history
            scratchpad = f"""Perspective A:
{perspective1[:300]}...

Critique A:
{critique1[:200]}...

Perspective B:
{perspective2[:300]}...

Critique B:
{critique2[:200]}...

Synthesis:
{synthesis[:300]}..."""

            return ExpertOutput(
                final_answer=final_answer,
                scratchpad=scratchpad,
                tool_calls=[],
                observations=[
                    f"Generated {2} perspectives",
                    f"Performed {2} critiques",
                    "Synthesized final answer",
                ],
                metadata=self._track_metadata(
                    start_time=start_time,
                    token_count=total_tokens,
                    estimated_cost=total_cost,
                ),
            )

        except Exception as e:
            logger.error(f"Debate generation failed: {e}")
            return ExpertOutput(
                final_answer="",
                error=f"Debate generation failed: {e}",
                metadata=self._track_metadata(start_time),
            )
