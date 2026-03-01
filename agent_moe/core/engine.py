"""
Agent Engine for Agent-MoE.

The main orchestration loop that coordinates routing, expert execution,
memory management, and fusion.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from agent_moe.core.embedder import StateEmbedder, create_embedder
from agent_moe.core.fuser import LLMFuser, create_fuser
from agent_moe.core.router import NoisyTopKRouter, create_router
from agent_moe.core.types import (
    AgentState,
    EngineConfig,
    ExpertOutput,
    ExpertType,
    MemoryView,
    RouteDecision,
    StepRecord,
    index_to_expert_type,
)
from agent_moe.experts.base import BaseExpert, ExpertRegistry, create_expert_pool
from agent_moe.memory.base import MemoryManager, MemoryStats
from agent_moe.tools.llm_client import LLMClient, create_llm_client

logger = logging.getLogger(__name__)


# =============================================================================
# Engine Result Types
# =============================================================================


@dataclass
class StepResult:
    """Result from a single engine step.

    Attributes:
        step_index: Index of this step
        route_decision: Routing decision made
        expert_outputs: Outputs from selected experts
        final_output: Final output (fused if K > 1)
        memory_stats: Memory statistics after step
        latency_ms: Step latency in milliseconds
    """

    step_index: int
    route_decision: RouteDecision
    expert_outputs: list[tuple[ExpertType, ExpertOutput]]
    final_output: ExpertOutput
    memory_stats: MemoryStats
    latency_ms: float = 0.0


@dataclass
class EngineResult:
    """Result from running the engine on a query.

    Attributes:
        query: Original query
        final_answer: Final answer produced
        trajectory: List of steps taken
        total_steps: Number of steps executed
        total_tokens: Total tokens used
        total_cost: Total estimated cost
        total_latency_ms: Total latency
        task_id: Task identifier
    """

    query: str
    final_answer: str
    trajectory: list[StepRecord]
    total_steps: int
    total_tokens: int = 0
    total_cost: float = 0.0
    total_latency_ms: float = 0.0
    task_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "query": self.query,
            "final_answer": self.final_answer,
            "total_steps": self.total_steps,
            "total_tokens": self.total_tokens,
            "total_cost": self.total_cost,
            "total_latency_ms": self.total_latency_ms,
            "task_id": self.task_id,
            "expert_sequence": [
                step.expert_type.value for step in self.trajectory
            ],
        }


# =============================================================================
# Agent Engine
# =============================================================================


class AgentEngine:
    """Main agent engine orchestrating the MoE architecture.

    The engine runs a multi-step loop:
    1. Retrieve memory for current state
    2. Embed state and route to experts
    3. Execute selected expert(s)
    4. Fuse outputs if K > 1
    5. Update memory with results
    6. Check termination conditions
    7. Repeat until done or max steps

    Memory runs every step (Plan A) but is NOT routed by MoE.
    """

    def __init__(
        self,
        config: Optional[EngineConfig] = None,
        llm_client: Optional[LLMClient] = None,
        embedder: Optional[StateEmbedder] = None,
        router: Optional[NoisyTopKRouter] = None,
        fuser: Optional[LLMFuser] = None,
        memory: Optional[MemoryManager] = None,
        experts: Optional[dict[ExpertType, BaseExpert]] = None,
    ):
        """Initialize the engine.

        Args:
            config: Engine configuration
            llm_client: Shared LLM client
            embedder: State embedder
            router: Expert router
            fuser: Output fuser
            memory: Memory manager
            experts: Expert pool
        """
        self.config = config or EngineConfig()

        # Initialize LLM client
        self.llm_client = llm_client or create_llm_client(config=self.config.llm)

        # Initialize components
        self.embedder = embedder or create_embedder(config=self.config.embedder)
        self.router = router or create_router(config=self.config.router)
        self.fuser = fuser or create_fuser(llm_client=self.llm_client)
        self.memory = memory or MemoryManager(config=self.config.memory)

        # Initialize expert pool
        if experts is not None:
            self.experts = experts
        else:
            self.experts = create_expert_pool(
                llm_client=self.llm_client,
                config=self.config.expert,
            )

        # Map expert types to indices
        self._expert_list = list(self.experts.keys())
        self._expert_to_idx = {e: i for i, e in enumerate(self._expert_list)}

    def _get_expert_by_index(self, idx: int) -> tuple[ExpertType, BaseExpert]:
        """Get expert by router index.

        Args:
            idx: Router index

        Returns:
            Tuple of (expert_type, expert_instance)
        """
        if idx < len(self._expert_list):
            expert_type = self._expert_list[idx]
            return expert_type, self.experts[expert_type]

        # Fallback to first expert
        expert_type = self._expert_list[0]
        return expert_type, self.experts[expert_type]

    def _check_termination(
        self,
        state: AgentState,
        output: ExpertOutput,
        step_idx: int,
    ) -> bool:
        """Check if the agent should terminate.

        Args:
            state: Current state
            output: Last expert output
            step_idx: Current step index

        Returns:
            True if should terminate
        """
        # Max steps reached
        if step_idx >= self.config.max_steps - 1:
            logger.debug(f"Terminating: max steps ({self.config.max_steps}) reached")
            return True

        # Expert provided final answer with high confidence
        if output.metadata.get("early_exit"):
            logger.debug("Terminating: early exit expert")
            return True

        # Error occurred
        if output.error:
            logger.debug(f"Terminating: error - {output.error}")
            return True

        # Answer seems complete (simple heuristic)
        if output.final_answer and len(output.final_answer) > 10:
            # Check if it looks like a complete answer
            answer_lower = output.final_answer.lower()
            if not any(
                marker in answer_lower
                for marker in ["need more", "let me", "i should", "unclear"]
            ):
                return True

        return False

    def _execute_experts(
        self,
        state: AgentState,
        route_decision: RouteDecision,
    ) -> list[tuple[ExpertType, ExpertOutput]]:
        """Execute selected experts.

        Args:
            state: Current agent state
            route_decision: Routing decision

        Returns:
            List of (expert_type, output) tuples
        """
        outputs: list[tuple[ExpertType, ExpertOutput]] = []

        for idx in route_decision.topk_indices:
            expert_type, expert = self._get_expert_by_index(idx)

            try:
                output = expert.generate(state)
                outputs.append((expert_type, output))
            except Exception as e:
                logger.error(f"Expert {expert_type.value} failed: {e}")
                outputs.append(
                    (
                        expert_type,
                        ExpertOutput(
                            final_answer="",
                            error=f"Expert execution failed: {e}",
                        ),
                    )
                )

        return outputs

    def _single_step(
        self,
        state: AgentState,
    ) -> StepResult:
        """Execute a single step of the engine loop.

        Args:
            state: Current agent state

        Returns:
            StepResult with outputs and updated state
        """
        start_time = time.time()
        step_idx = state.current_step

        # 1. Retrieve memory (Plan A - every step)
        memory_view = self.memory.retrieve(
            state,
            k=self.config.memory.retrieval_top_k,
        )
        state.memory = memory_view

        # 2. Embed state
        with torch.no_grad():
            h_x = self.embedder.embed(state, use_cache=True)

        # 3. Route to experts
        self.router.eval()  # Disable noise during inference
        route_decision = self.router(h_x)

        logger.debug(
            f"Step {step_idx}: Routed to {route_decision.expert_names} "
            f"with probs {route_decision.topk_probs}"
        )

        # 4. Execute selected experts
        expert_outputs = self._execute_experts(state, route_decision)

        # 5. Fuse if K > 1
        if len(expert_outputs) > 1:
            final_output = self.fuser.fuse(state, expert_outputs, route_decision)
        else:
            final_output = expert_outputs[0][1] if expert_outputs else ExpertOutput(
                final_answer="",
                error="No expert output",
            )

        # 6. Update scratchpad
        if final_output.scratchpad:
            state.append_to_scratchpad(final_output.scratchpad)

        # 7. Create step record
        step_record = StepRecord(
            step_index=step_idx,
            expert_type=expert_outputs[0][0] if expert_outputs else ExpertType.COT,
            expert_output=final_output,
            route_decision=route_decision,
            memory_view=memory_view,
        )

        # 8. Memory post-step update (Plan A)
        new_items = self.memory.post_step_update(
            state=state,
            step=step_record,
            expert_output=final_output,
            reward=None,  # Reward computed later
        )
        self.memory.write(new_items)
        self.memory.compress_if_needed()

        # 9. Add to trajectory
        state.trajectory.append(step_record)

        latency_ms = (time.time() - start_time) * 1000

        return StepResult(
            step_index=step_idx,
            route_decision=route_decision,
            expert_outputs=expert_outputs,
            final_output=final_output,
            memory_stats=self.memory.get_stats(),
            latency_ms=latency_ms,
        )

    def run(
        self,
        query: str,
        task_id: Optional[str] = None,
    ) -> EngineResult:
        """Run the engine on a query.

        Args:
            query: User query to process
            task_id: Optional task identifier

        Returns:
            EngineResult with final answer and trajectory
        """
        start_time = time.time()

        # Initialize state
        task_id = task_id or str(uuid.uuid4())[:12]
        state = AgentState(
            query=query,
            task_id=task_id,
        )

        # Reset memory for new task
        self.memory.reset(task_id)

        # Initialize counters
        total_tokens = 0
        total_cost = 0.0

        final_answer = ""

        # Run main loop
        for step_idx in range(self.config.max_steps):
            step_result = self._single_step(state)

            # Accumulate costs
            if step_result.final_output.metadata:
                total_tokens += step_result.final_output.token_count
                total_cost += step_result.final_output.estimated_cost

            # Log step
            logger.info(
                f"Step {step_idx}: {step_result.route_decision.expert_names} "
                f"({step_result.latency_ms:.0f}ms) "
                f"Memory: {step_result.memory_stats.l1_item_count} items"
            )

            # Update final answer
            if step_result.final_output.final_answer:
                final_answer = step_result.final_output.final_answer

            # Check termination
            if self._check_termination(state, step_result.final_output, step_idx):
                break

        total_latency = (time.time() - start_time) * 1000

        return EngineResult(
            query=query,
            final_answer=final_answer,
            trajectory=state.trajectory,
            total_steps=len(state.trajectory),
            total_tokens=total_tokens,
            total_cost=total_cost,
            total_latency_ms=total_latency,
            task_id=task_id,
        )

    def run_batch(
        self,
        queries: list[str],
    ) -> list[EngineResult]:
        """Run the engine on a batch of queries.

        Args:
            queries: List of queries to process

        Returns:
            List of EngineResults
        """
        results = []
        for query in queries:
            result = self.run(query)
            results.append(result)
        return results


# =============================================================================
# Training-Aware Engine
# =============================================================================


class TrainingEngine(AgentEngine):
    """Engine with training support.

    Extends the base engine with methods for collecting training data
    and computing rewards.
    """

    def __init__(
        self,
        config: Optional[EngineConfig] = None,
        **kwargs,
    ):
        """Initialize the training engine.

        Args:
            config: Engine configuration
            **kwargs: Additional arguments for base engine
        """
        super().__init__(config=config, **kwargs)

        # Training parameters
        self.lambda_cost = self.config.train.lambda_cost
        self.mu_verbosity = self.config.train.mu_verbosity
        self.early_exit_bonus = self.config.train.early_exit_bonus

    def compute_reward(
        self,
        correctness: float,
        output: ExpertOutput,
    ) -> float:
        """Compute reward for an expert output.

        Reward = correctness - lambda_cost * cost - mu_verbosity * verbosity + early_exit_bonus

        Args:
            correctness: Correctness score (0.0 to 1.0)
            output: Expert output

        Returns:
            Computed reward
        """
        # Cost proxy (normalized token count)
        cost_proxy = output.token_count / 1000.0

        # Verbosity proxy (answer length)
        verbosity = len(output.final_answer) / 500.0

        reward = correctness
        reward -= self.lambda_cost * cost_proxy
        reward -= self.mu_verbosity * verbosity

        # Early exit bonus
        if output.metadata.get("early_exit"):
            reward += self.early_exit_bonus

        return reward

    def collect_training_sample(
        self,
        query: str,
        ground_truth: str,
        metric_fn: callable,
    ) -> dict[str, Any]:
        """Collect a training sample by running all experts.

        Args:
            query: Query to process
            ground_truth: Ground truth answer
            metric_fn: Function to compute correctness

        Returns:
            Training sample dictionary
        """
        state = AgentState(query=query)

        # Embed state
        with torch.no_grad():
            h_x = self.embedder.embed(state, use_cache=True)

        # Run each expert
        expert_outputs: dict[ExpertType, ExpertOutput] = {}
        correctness_scores: dict[ExpertType, float] = {}
        rewards: dict[ExpertType, float] = {}

        for expert_type, expert in self.experts.items():
            try:
                output = expert.generate(state)
                expert_outputs[expert_type] = output

                # Compute correctness
                correctness = metric_fn(output.final_answer, ground_truth)
                correctness_scores[expert_type] = correctness

                # Compute reward
                reward = self.compute_reward(correctness, output)
                rewards[expert_type] = reward

            except Exception as e:
                logger.error(f"Expert {expert_type.value} failed: {e}")
                expert_outputs[expert_type] = ExpertOutput(
                    final_answer="",
                    error=str(e),
                )
                correctness_scores[expert_type] = 0.0
                rewards[expert_type] = -1.0

        # Find best expert
        best_expert = max(rewards, key=rewards.get)
        best_idx = self._expert_to_idx.get(best_expert, 0)

        # Compute soft targets (optional, for top-2)
        sorted_rewards = sorted(rewards.items(), key=lambda x: x[1], reverse=True)
        soft_targets = [0.0] * len(self._expert_list)
        if len(sorted_rewards) >= 2:
            # Top-2 soft labels with normalized rewards
            top2 = sorted_rewards[:2]
            total = sum(r for _, r in top2)
            if total > 0:
                for expert_type, reward in top2:
                    idx = self._expert_to_idx.get(expert_type, 0)
                    soft_targets[idx] = reward / total
            else:
                soft_targets[best_idx] = 1.0
        else:
            soft_targets[best_idx] = 1.0

        return {
            "query": query,
            "ground_truth": ground_truth,
            "state_embedding": h_x.tolist(),
            "expert_outputs": {k.value: v.to_dict() for k, v in expert_outputs.items()},
            "correctness_scores": {k.value: v for k, v in correctness_scores.items()},
            "rewards": {k.value: v for k, v in rewards.items()},
            "target_expert": best_idx,
            "soft_targets": soft_targets,
        }


# =============================================================================
# Factory Function
# =============================================================================


def create_engine(
    config: Optional[EngineConfig] = None,
    training: bool = False,
) -> AgentEngine:
    """Create an engine instance.

    Args:
        config: Engine configuration
        training: Whether to create a training engine

    Returns:
        Engine instance
    """
    if training:
        return TrainingEngine(config=config)

    return AgentEngine(config=config)
