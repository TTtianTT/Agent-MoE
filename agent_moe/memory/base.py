"""
Base memory interfaces and manager for Agent-MoE (Plan A).

Memory is a first-class subsystem but NOT routed by the MoE router.
Memory retrieval + write-back run every step with strict budgets.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from agent_moe.core.types import (
    AgentState,
    ExpertOutput,
    MemoryConfig,
    MemoryItem,
    MemoryLayer,
    MemoryView,
    StepRecord,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Base Memory Interface
# =============================================================================


class BaseMemory(ABC):
    """Abstract base class for memory implementations.

    All memory layers must implement this interface.
    """

    @abstractmethod
    def retrieve(
        self,
        state: AgentState,
        k: int,
    ) -> list[MemoryItem]:
        """Retrieve relevant memory items.

        Args:
            state: Current agent state
            k: Number of items to retrieve

        Returns:
            List of retrieved memory items
        """
        pass

    @abstractmethod
    def write(self, items: list[MemoryItem]) -> None:
        """Write items to memory.

        Args:
            items: Items to store
        """
        pass

    @abstractmethod
    def clear(self) -> None:
        """Clear all items from memory."""
        pass

    @abstractmethod
    def size(self) -> int:
        """Get the number of items in memory."""
        pass


# =============================================================================
# Memory Statistics
# =============================================================================


@dataclass
class MemoryStats:
    """Statistics about memory usage.

    Attributes:
        l1_item_count: Number of items in L1 buffer
        l2_summary_chars: Characters in L2 summary
        total_char_budget_used: Total characters used
        retrieval_count: Number of items retrieved
        compression_count: Number of compressions performed
        cache_hits: Number of cache hits
        cache_misses: Number of cache misses
    """

    l1_item_count: int = 0
    l2_summary_chars: int = 0
    total_char_budget_used: int = 0
    retrieval_count: int = 0
    compression_count: int = 0
    cache_hits: int = 0
    cache_misses: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "l1_item_count": self.l1_item_count,
            "l2_summary_chars": self.l2_summary_chars,
            "total_char_budget_used": self.total_char_budget_used,
            "retrieval_count": self.retrieval_count,
            "compression_count": self.compression_count,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
        }


# =============================================================================
# Memory Manager
# =============================================================================


class MemoryManager:
    """Central memory manager for Agent-MoE (Plan A).

    Coordinates all memory layers and enforces budgets.

    Memory Layers:
    - L0 Working/Scratchpad: Stored in AgentState (no retrieval mechanism)
    - L1 Episodic Buffer: Append-only task memory
    - L2 Compressed Summary: Task-level summary when budget exceeded
    - L4 Cache: Tool results and embeddings

    Integration (every step):
    1. memory_view = memory.retrieve(state, k=mem_topk)
    2. state.memory = memory_view
    3. Router selects experts; experts execute
    4. new_items = memory.post_step_update(...)
    5. memory.write(new_items) + memory.compress_if_needed()
    6. Log retrieved ids, memory size, compression flags, budget usage
    """

    def __init__(
        self,
        config: Optional[MemoryConfig] = None,
        episodic_buffer: Optional["BaseMemory"] = None,
        compressor: Optional["MemoryCompressor"] = None,
    ):
        """Initialize the memory manager.

        Args:
            config: Memory configuration
            episodic_buffer: L1 episodic buffer implementation
            compressor: L2 compressor implementation
        """
        from agent_moe.memory.episodic import EpisodicBuffer
        from agent_moe.memory.compressor import MemoryCompressor

        self.config = config or MemoryConfig()

        # Initialize layers
        self.episodic = episodic_buffer or EpisodicBuffer(
            capacity=self.config.l1_capacity,
            default_ttl=self.config.l1_default_ttl,
            enable_dedup=self.config.enable_dedup,
            importance_decay=self.config.importance_decay,
        )

        self.compressor = compressor or MemoryCompressor(
            target_chars=self.config.compression_target_chars,
        )

        # L2 compressed summary
        self._compressed_summary: Optional[str] = None

        # Current task state
        self._current_task_id: str = ""
        self._stats = MemoryStats()

    def retrieve(
        self,
        state: AgentState,
        k: Optional[int] = None,
    ) -> MemoryView:
        """Retrieve memory view for current state.

        Args:
            state: Current agent state
            k: Number of items to retrieve (uses config default if None)

        Returns:
            MemoryView with retrieved items and summary
        """
        k = k if k is not None else self.config.retrieval_top_k

        # Retrieve from L1 episodic buffer
        items = self.episodic.retrieve(state, k)
        self._stats.retrieval_count += len(items)

        # Build memory view with budget enforcement
        memory_view = self._build_memory_view(items)

        logger.debug(
            f"Retrieved {len(items)} items, "
            f"budget used: {memory_view.char_budget_used}/{self.config.char_budget}"
        )

        return memory_view

    def _build_memory_view(
        self,
        items: list[MemoryItem],
    ) -> MemoryView:
        """Build a MemoryView with budget enforcement.

        Truncation priority:
        1. Keep summary first (L2)
        2. Select L1 items by importance + recency

        Args:
            items: Retrieved memory items

        Returns:
            Budget-enforced MemoryView
        """
        char_budget = self.config.char_budget
        item_budget = self.config.item_budget
        char_used = 0

        # Summary has highest priority
        summary = self._compressed_summary
        if summary:
            char_used += len(summary)

        # Sort items by importance (descending) and recency
        sorted_items = sorted(
            items,
            key=lambda x: (x.importance, x.timestamp),
            reverse=True,
        )

        # Select items within budget
        selected_items: list[MemoryItem] = []
        selected_ids: list[str] = []

        for item in sorted_items:
            if len(selected_items) >= item_budget:
                break

            item_chars = len(item.content)
            if char_used + item_chars > char_budget:
                # Try truncation
                available = char_budget - char_used
                if available > 100:  # Minimum useful content
                    truncated_content = item.content[:available] + "..."
                    truncated_item = MemoryItem(
                        id=item.id,
                        content=truncated_content,
                        layer=item.layer,
                        importance=item.importance,
                        timestamp=item.timestamp,
                        task_id=item.task_id,
                        step_index=item.step_index,
                        metadata={**item.metadata, "truncated": True},
                    )
                    selected_items.append(truncated_item)
                    selected_ids.append(item.id)
                    char_used += len(truncated_content)
                break

            selected_items.append(item)
            selected_ids.append(item.id)
            char_used += item_chars

        self._stats.total_char_budget_used = char_used

        return MemoryView(
            items=selected_items,
            summary=summary,
            total_items_in_buffer=self.episodic.size(),
            char_budget_used=char_used,
            retrieved_ids=selected_ids,
            compression_triggered=self._compressed_summary is not None,
        )

    def write(self, items: list[MemoryItem]) -> None:
        """Write items to memory.

        Args:
            items: Items to store
        """
        if not items:
            return

        # Set task_id on items
        for item in items:
            if not item.task_id:
                item.task_id = self._current_task_id

        self.episodic.write(items)
        self._stats.l1_item_count = self.episodic.size()

        logger.debug(f"Wrote {len(items)} items, total: {self.episodic.size()}")

    def post_step_update(
        self,
        state: AgentState,
        step: StepRecord,
        expert_output: ExpertOutput,
        reward: Optional[float] = None,
    ) -> list[MemoryItem]:
        """Update memory after a step.

        Creates new memory items from the step's output and observations.

        Args:
            state: Current agent state
            step: The completed step record
            expert_output: Output from the expert
            reward: Optional reward signal

        Returns:
            List of new memory items created
        """
        new_items: list[MemoryItem] = []

        # Create item from expert output
        if expert_output.final_answer:
            # Calculate importance based on reward and expert confidence
            importance = 0.5
            if reward is not None:
                importance = max(0.0, min(1.0, 0.5 + reward * 0.5))

            output_item = MemoryItem(
                id=MemoryItem.generate_id(),
                content=f"Step {step.step_index}: {expert_output.final_answer}",
                layer=MemoryLayer.L1_EPISODIC,
                importance=importance,
                task_id=state.task_id,
                step_index=step.step_index,
                metadata={
                    "expert_type": step.expert_type.value,
                    "reward": reward,
                    "token_count": expert_output.token_count,
                },
            )
            new_items.append(output_item)

        # Create items from observations
        for i, obs in enumerate(expert_output.observations):
            obs_item = MemoryItem(
                id=MemoryItem.generate_id(),
                content=f"Observation: {obs}",
                layer=MemoryLayer.L1_EPISODIC,
                importance=0.4,  # Observations have moderate importance
                task_id=state.task_id,
                step_index=step.step_index,
                metadata={
                    "observation_index": i,
                    "expert_type": step.expert_type.value,
                },
            )
            new_items.append(obs_item)

        # Create item from scratchpad if present
        if expert_output.scratchpad:
            scratchpad_item = MemoryItem(
                id=MemoryItem.generate_id(),
                content=f"Reasoning: {expert_output.scratchpad[:500]}",
                layer=MemoryLayer.L1_EPISODIC,
                importance=0.3,  # Scratchpad has lower importance
                task_id=state.task_id,
                step_index=step.step_index,
                metadata={
                    "type": "scratchpad",
                    "truncated": len(expert_output.scratchpad) > 500,
                },
            )
            new_items.append(scratchpad_item)

        return new_items

    def compress_if_needed(self) -> bool:
        """Compress memory if threshold exceeded.

        Returns:
            True if compression was triggered
        """
        if self.episodic.size() < self.config.l2_trigger_threshold:
            return False

        # Get all items for compression
        all_items = self.episodic._get_all_items()

        # Compress to summary
        summary = self.compressor.compress(all_items)
        self._compressed_summary = summary

        # Clear old items but keep recent ones
        recent_count = self.config.l2_trigger_threshold // 2
        self.episodic.trim_to(recent_count)

        self._stats.compression_count += 1
        self._stats.l2_summary_chars = len(summary) if summary else 0

        logger.info(
            f"Compression triggered: {len(all_items)} items -> summary "
            f"({len(summary) if summary else 0} chars) + {recent_count} recent"
        )

        return True

    def reset(self, task_id: str) -> None:
        """Reset memory for a new task/episode.

        Args:
            task_id: New task identifier
        """
        self._current_task_id = task_id
        self.episodic.clear()
        self._compressed_summary = None
        self._stats = MemoryStats()

        logger.debug(f"Memory reset for task: {task_id}")

    def get_stats(self) -> MemoryStats:
        """Get current memory statistics.

        Returns:
            MemoryStats with current usage
        """
        self._stats.l1_item_count = self.episodic.size()
        self._stats.l2_summary_chars = (
            len(self._compressed_summary) if self._compressed_summary else 0
        )
        return self._stats

    @property
    def current_task_id(self) -> str:
        """Get the current task ID."""
        return self._current_task_id


# =============================================================================
# Import for type hints
# =============================================================================

# These are imported at runtime to avoid circular imports
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent_moe.memory.compressor import MemoryCompressor
