"""
Ensemble Expert for Agent-MoE.

Combines outputs from multiple runs using voting/aggregation.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from typing import Optional

from agent_moe.core.types import AgentState, ExpertConfig, ExpertOutput, ExpertType
from agent_moe.experts.base import BaseExpert, ExpertRegistry
from agent_moe.tools.llm_client import LLMClient, Message

logger = logging.getLogger(__name__)


ENSEMBLE_PROMPT = """Solve this problem. Provide your answer directly.

{context}

Answer:"""


AGGREGATION_PROMPT = """Given these candidate answers to a question, determine the best answer.

Question: {query}

Candidate Answers:
{candidates}

Analyze the candidates and provide the most likely correct answer:

BEST ANSWER:"""


@ExpertRegistry.register(ExpertType.ENSEMBLE)
class EnsembleExpert(BaseExpert):
    """Ensemble expert using self-consistency.

    Generates multiple answers at different temperatures and
    aggregates them using majority voting or LLM synthesis.
    """

    expert_type = ExpertType.ENSEMBLE

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        config: Optional[ExpertConfig] = None,
        ensemble_size: int = 3,
        temperatures: Optional[list[float]] = None,
        use_voting: bool = True,
    ):
        """Initialize the ensemble expert.

        Args:
            llm_client: LLM client for generation
            config: Expert configuration
            ensemble_size: Number of samples to generate
            temperatures: Temperatures for each sample
            use_voting: Whether to use voting (else LLM aggregation)
        """
        super().__init__(llm_client=llm_client, config=config)

        self.ensemble_size = config.ensemble_size if config else ensemble_size
        self.temperatures = temperatures or [0.5, 0.7, 0.9][: self.ensemble_size]
        self.use_voting = use_voting

        # Pad temperatures if needed
        while len(self.temperatures) < self.ensemble_size:
            self.temperatures.append(0.7)

    def _generate_candidate(
        self,
        state: AgentState,
        temperature: float,
    ) -> str:
        """Generate a single candidate answer.

        Args:
            state: Agent state
            temperature: Sampling temperature

        Returns:
            Generated answer
        """
        context = self._create_context(state)
        prompt = ENSEMBLE_PROMPT.format(context=context)

        response = self.llm_client.chat(
            messages=[Message(role="user", content=prompt)],
            temperature=temperature,
            max_tokens=512,
        )

        return response.content.strip()

    def _extract_answer_key(self, answer: str) -> str:
        """Extract a normalized key for voting.

        Args:
            answer: Raw answer text

        Returns:
            Normalized key for comparison
        """
        # For numeric answers, extract the number
        import re

        numbers = re.findall(r"[-+]?\d*\.?\d+", answer)
        if numbers:
            return numbers[-1]  # Use last number (often the final answer)

        # For text answers, normalize
        key = answer.lower().strip()
        # Remove common filler words
        for word in ["the answer is", "answer:", "the result is"]:
            key = key.replace(word, "")

        return key.strip()[:100]  # Limit length

    def _aggregate_by_voting(
        self,
        candidates: list[str],
    ) -> tuple[str, dict[str, int]]:
        """Aggregate answers using majority voting.

        Args:
            candidates: List of candidate answers

        Returns:
            Tuple of (best_answer, vote_counts)
        """
        # Extract keys
        keys = [self._extract_answer_key(c) for c in candidates]

        # Count votes
        vote_counts = Counter(keys)

        # Get most common
        most_common = vote_counts.most_common(1)[0]
        best_key = most_common[0]

        # Find original answer for this key
        for candidate, key in zip(candidates, keys):
            if key == best_key:
                return candidate, dict(vote_counts)

        return candidates[0], dict(vote_counts)

    def _aggregate_by_llm(
        self,
        query: str,
        candidates: list[str],
    ) -> str:
        """Aggregate answers using LLM synthesis.

        Args:
            query: Original query
            candidates: Candidate answers

        Returns:
            Synthesized answer
        """
        candidates_text = "\n".join(
            f"{i + 1}. {c[:200]}" for i, c in enumerate(candidates)
        )

        prompt = AGGREGATION_PROMPT.format(
            query=query,
            candidates=candidates_text,
        )

        response = self.llm_client.chat(
            messages=[Message(role="user", content=prompt)],
            temperature=0.3,
            max_tokens=256,
        )

        content = response.content
        if "BEST ANSWER:" in content:
            content = content.split("BEST ANSWER:", 1)[1].strip()

        return content

    def generate(self, state: AgentState) -> ExpertOutput:
        """Generate a response using ensemble.

        Args:
            state: Current agent state

        Returns:
            ExpertOutput with aggregated answer
        """
        start_time = time.time()
        total_tokens = 0
        total_cost = 0.0

        try:
            # Generate candidates
            candidates: list[str] = []
            for i in range(self.ensemble_size):
                temp = self.temperatures[i]
                candidate = self._generate_candidate(state, temp)
                candidates.append(candidate)

            # Aggregate
            if self.use_voting:
                final_answer, vote_counts = self._aggregate_by_voting(candidates)
                aggregation_info = f"Voting: {vote_counts}"
            else:
                final_answer = self._aggregate_by_llm(state.query, candidates)
                aggregation_info = "LLM aggregation"

            # Build scratchpad
            scratchpad_parts = [f"Generated {len(candidates)} candidates:"]
            for i, c in enumerate(candidates):
                scratchpad_parts.append(f"{i + 1}. (temp={self.temperatures[i]}): {c[:100]}...")
            scratchpad_parts.append(f"\n{aggregation_info}")

            return ExpertOutput(
                final_answer=final_answer,
                scratchpad="\n".join(scratchpad_parts),
                tool_calls=[],
                observations=[
                    f"Generated {self.ensemble_size} candidates",
                    aggregation_info,
                ],
                metadata=self._track_metadata(
                    start_time=start_time,
                    token_count=total_tokens,
                    estimated_cost=total_cost,
                ),
            )

        except Exception as e:
            logger.error(f"Ensemble generation failed: {e}")
            return ExpertOutput(
                final_answer="",
                error=f"Ensemble generation failed: {e}",
                metadata=self._track_metadata(start_time),
            )
