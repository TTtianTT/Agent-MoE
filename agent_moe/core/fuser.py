"""
LLM-as-a-Fuser for Agent-MoE.

When K > 1 experts are selected, the fuser synthesizes their outputs
into a final coherent answer using an LLM.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from agent_moe.core.types import (
    AgentState,
    ExpertOutput,
    ExpertType,
    RouteDecision,
    ToolCall,
)
from agent_moe.tools.llm_client import LLMClient, Message

logger = logging.getLogger(__name__)


FUSER_SYSTEM_PROMPT = """You are an expert synthesizer. Your task is to combine multiple expert responses into a single, coherent, high-quality answer.

Given:
1. The original question/query
2. Multiple expert responses with their confidence weights
3. Optional context from previous reasoning

You must:
- Analyze each expert's response and identify the most accurate and relevant information
- Resolve any contradictions by favoring higher-confidence responses or finding consensus
- Synthesize a unified answer that incorporates the best elements from each expert
- Be concise but comprehensive
- Output ONLY the final synthesized answer, no meta-commentary

Format your output as:
ANSWER: [Your synthesized answer here]"""


FUSER_PROMPT_TEMPLATE = """# Query
{query}

# Expert Responses
{expert_responses}

# Previous Context
{context}

Synthesize these expert responses into a single, high-quality answer."""


class LLMFuser:
    """Fuses multiple expert outputs using an LLM.

    When the router selects K > 1 experts, this fuser combines their
    outputs into a single coherent response. The fusion takes into
    account the routing probabilities as confidence weights.
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        temperature: float = 0.3,
        max_tokens: int = 1024,
    ):
        """Initialize the fuser.

        Args:
            llm_client: LLM client for fusion (creates default if None)
            temperature: Sampling temperature for fusion
            max_tokens: Maximum tokens for fusion output
        """
        if llm_client is None:
            from agent_moe.tools.llm_client import create_llm_client

            llm_client = create_llm_client()

        self.llm_client = llm_client
        self.temperature = temperature
        self.max_tokens = max_tokens

    def fuse(
        self,
        state: AgentState,
        expert_outputs: list[tuple[ExpertType, ExpertOutput]],
        route_decision: RouteDecision,
    ) -> ExpertOutput:
        """Fuse multiple expert outputs into a single response.

        Args:
            state: Current agent state
            expert_outputs: List of (expert_type, output) tuples
            route_decision: Routing decision with probabilities

        Returns:
            Fused ExpertOutput
        """
        start_time = time.time()

        if not expert_outputs:
            return ExpertOutput(
                final_answer="",
                error="No expert outputs to fuse",
            )

        # If only one expert, return directly
        if len(expert_outputs) == 1:
            return expert_outputs[0][1]

        # Build expert responses section
        expert_responses_parts: list[str] = []

        for i, (expert_type, output) in enumerate(expert_outputs):
            # Get probability for this expert
            prob = 1.0 / len(expert_outputs)  # Default uniform
            if i < len(route_decision.topk_probs):
                prob = route_decision.topk_probs[i]

            response_text = f"""## Expert {i + 1}: {expert_type.value.upper()} (confidence: {prob:.2%})
Answer: {output.final_answer}
"""
            if output.scratchpad:
                # Include reasoning if available (truncated)
                reasoning = output.scratchpad[:500]
                if len(output.scratchpad) > 500:
                    reasoning += "..."
                response_text += f"Reasoning: {reasoning}\n"

            if output.observations:
                response_text += f"Observations: {'; '.join(output.observations[:3])}\n"

            expert_responses_parts.append(response_text)

        # Build context from state
        context = ""
        if state.scratchpad:
            context = state.scratchpad[:500]
        if state.memory.summary:
            context += f"\n{state.memory.summary}"

        # Build prompt
        prompt = FUSER_PROMPT_TEMPLATE.format(
            query=state.query,
            expert_responses="\n".join(expert_responses_parts),
            context=context if context else "None",
        )

        # Call LLM
        try:
            response = self.llm_client.chat(
                messages=[
                    Message(role="system", content=FUSER_SYSTEM_PROMPT),
                    Message(role="user", content=prompt),
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            # Extract answer
            content = response.content
            final_answer = content

            # Try to extract from ANSWER: format
            if "ANSWER:" in content:
                final_answer = content.split("ANSWER:", 1)[1].strip()

            latency_ms = (time.time() - start_time) * 1000

            # Aggregate metadata
            total_tokens = response.total_tokens
            estimated_cost = response.estimated_cost

            for _, output in expert_outputs:
                total_tokens += output.token_count
                estimated_cost += output.estimated_cost

            # Collect all tool calls from experts
            all_tool_calls: list[ToolCall] = []
            all_observations: list[str] = []
            for _, output in expert_outputs:
                all_tool_calls.extend(output.tool_calls)
                all_observations.extend(output.observations)

            return ExpertOutput(
                final_answer=final_answer,
                scratchpad=f"Fused from {len(expert_outputs)} experts: "
                + ", ".join(e.value for e, _ in expert_outputs),
                tool_calls=all_tool_calls,
                observations=all_observations,
                metadata={
                    "fused": True,
                    "num_experts": len(expert_outputs),
                    "expert_types": [e.value for e, _ in expert_outputs],
                    "fusion_tokens": response.total_tokens,
                    "total_tokens": total_tokens,
                    "estimated_cost": estimated_cost,
                    "latency_ms": latency_ms,
                    "model": response.model,
                },
            )

        except Exception as e:
            logger.error(f"Fusion failed: {e}")

            # Fall back to highest-confidence expert
            best_output = expert_outputs[0][1]
            return ExpertOutput(
                final_answer=best_output.final_answer,
                scratchpad=best_output.scratchpad,
                tool_calls=best_output.tool_calls,
                observations=best_output.observations,
                metadata={
                    **best_output.metadata,
                    "fusion_failed": True,
                    "fusion_error": str(e),
                },
                error=f"Fusion failed, using top expert: {e}",
            )

    async def fuse_async(
        self,
        state: AgentState,
        expert_outputs: list[tuple[ExpertType, ExpertOutput]],
        route_decision: RouteDecision,
    ) -> ExpertOutput:
        """Async version of fuse (for future parallel execution).

        Currently wraps the sync version. Will be fully async in future.

        Args:
            state: Current agent state
            expert_outputs: List of (expert_type, output) tuples
            route_decision: Routing decision

        Returns:
            Fused ExpertOutput
        """
        # TODO: Implement true async LLM calls
        return self.fuse(state, expert_outputs, route_decision)


class WeightedAverageFuser:
    """Simple weighted average fuser (no LLM).

    Combines expert outputs using a weighted average based on
    routing probabilities. Useful for simple numeric answers.
    """

    def fuse(
        self,
        state: AgentState,
        expert_outputs: list[tuple[ExpertType, ExpertOutput]],
        route_decision: RouteDecision,
    ) -> ExpertOutput:
        """Fuse using weighted selection/combination.

        Args:
            state: Current agent state
            expert_outputs: Expert outputs to fuse
            route_decision: Routing decision

        Returns:
            Fused output
        """
        if not expert_outputs:
            return ExpertOutput(final_answer="", error="No expert outputs")

        if len(expert_outputs) == 1:
            return expert_outputs[0][1]

        # Use highest-probability expert as base
        best_idx = 0
        best_prob = 0.0
        for i, (_, _) in enumerate(expert_outputs):
            if i < len(route_decision.topk_probs):
                if route_decision.topk_probs[i] > best_prob:
                    best_prob = route_decision.topk_probs[i]
                    best_idx = i

        best_output = expert_outputs[best_idx][1]

        # Combine scratchpads
        combined_scratchpad_parts = []
        for i, (expert_type, output) in enumerate(expert_outputs):
            prob = route_decision.topk_probs[i] if i < len(route_decision.topk_probs) else 0.0
            combined_scratchpad_parts.append(
                f"[{expert_type.value} ({prob:.2%})]: {output.final_answer}"
            )

        return ExpertOutput(
            final_answer=best_output.final_answer,
            scratchpad="\n".join(combined_scratchpad_parts),
            tool_calls=[tc for _, o in expert_outputs for tc in o.tool_calls],
            observations=[obs for _, o in expert_outputs for obs in o.observations],
            metadata={
                "fused": True,
                "fusion_method": "weighted_selection",
                "num_experts": len(expert_outputs),
                "selected_expert": expert_outputs[best_idx][0].value,
                "selected_prob": best_prob,
            },
        )


# =============================================================================
# Factory Function
# =============================================================================


def create_fuser(
    llm_client: Optional[LLMClient] = None,
    use_llm: bool = True,
) -> LLMFuser | WeightedAverageFuser:
    """Create a fuser instance.

    Args:
        llm_client: LLM client for LLM-based fusion
        use_llm: Whether to use LLM fusion (default True)

    Returns:
        Fuser instance
    """
    if use_llm:
        return LLMFuser(llm_client=llm_client)

    return WeightedAverageFuser()
