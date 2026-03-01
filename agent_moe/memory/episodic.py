"""
L1 Episodic Buffer for Agent-MoE.

Append-only task memory with capacity limits, TTL, importance scoring, and dedup.
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections import OrderedDict
from typing import Optional

from agent_moe.core.types import (
    AgentState,
    MemoryItem,
    MemoryLayer,
)
from agent_moe.memory.base import BaseMemory

logger = logging.getLogger(__name__)


class EpisodicBuffer(BaseMemory):
    """L1 Episodic Buffer implementation.

    An append-only task memory buffer with:
    - Configurable capacity limits
    - Optional TTL (time-to-live) for items
    - Importance scoring for retrieval prioritization
    - Optional deduplication

    Items are stored in insertion order and retrieved based on
    importance and recency.
    """

    def __init__(
        self,
        capacity: int = 100,
        default_ttl: Optional[float] = None,
        enable_dedup: bool = True,
        importance_decay: float = 0.95,
    ):
        """Initialize the episodic buffer.

        Args:
            capacity: Maximum number of items to store
            default_ttl: Default time-to-live in seconds (None = no expiry)
            enable_dedup: Whether to deduplicate items by content hash
            importance_decay: Decay factor applied to importance over time
        """
        self.capacity = capacity
        self.default_ttl = default_ttl
        self.enable_dedup = enable_dedup
        self.importance_decay = importance_decay

        # Storage: OrderedDict maintains insertion order
        self._items: OrderedDict[str, MemoryItem] = OrderedDict()

        # Content hash -> item_id for dedup
        self._content_hashes: dict[str, str] = {}

    def _content_hash(self, content: str) -> str:
        """Generate a hash for content deduplication."""
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def _apply_importance_decay(self) -> None:
        """Apply importance decay to all items based on age."""
        current_time = time.time()

        for item in self._items.values():
            age_seconds = current_time - item.timestamp
            # Decay importance over time (halves roughly every hour)
            decay_steps = age_seconds / 3600
            item.importance *= self.importance_decay ** decay_steps

    def _evict_if_needed(self) -> None:
        """Evict items if capacity is exceeded."""
        while len(self._items) > self.capacity:
            # Remove oldest item (first in OrderedDict)
            oldest_id = next(iter(self._items))
            removed = self._items.pop(oldest_id)

            # Remove from content hash index
            content_hash = self._content_hash(removed.content)
            self._content_hashes.pop(content_hash, None)

            logger.debug(f"Evicted oldest item: {oldest_id}")

    def _remove_expired(self) -> int:
        """Remove expired items.

        Returns:
            Number of items removed
        """
        if self.default_ttl is None:
            return 0

        current_time = time.time()
        expired_ids: list[str] = []

        for item_id, item in self._items.items():
            if item.is_expired(current_time):
                expired_ids.append(item_id)

        for item_id in expired_ids:
            item = self._items.pop(item_id)
            content_hash = self._content_hash(item.content)
            self._content_hashes.pop(content_hash, None)

        if expired_ids:
            logger.debug(f"Removed {len(expired_ids)} expired items")

        return len(expired_ids)

    def retrieve(
        self,
        state: AgentState,
        k: int,
    ) -> list[MemoryItem]:
        """Retrieve top-k items by importance and recency.

        Args:
            state: Current agent state (used for context-aware retrieval)
            k: Number of items to retrieve

        Returns:
            List of top-k memory items
        """
        # Remove expired items first
        self._remove_expired()

        # Apply importance decay
        self._apply_importance_decay()

        # Sort by importance (primary) and timestamp (secondary, more recent first)
        sorted_items = sorted(
            self._items.values(),
            key=lambda x: (x.importance, x.timestamp),
            reverse=True,
        )

        # Filter by task_id if set
        if state.task_id:
            sorted_items = [
                item for item in sorted_items
                if not item.task_id or item.task_id == state.task_id
            ]

        return sorted_items[:k]

    def write(self, items: list[MemoryItem]) -> None:
        """Write items to the buffer.

        Args:
            items: Items to store
        """
        for item in items:
            # Set layer if not set
            if item.layer != MemoryLayer.L1_EPISODIC:
                item.layer = MemoryLayer.L1_EPISODIC

            # Set TTL if not set
            if item.ttl is None and self.default_ttl is not None:
                item.ttl = self.default_ttl

            # Check for duplicates
            if self.enable_dedup:
                content_hash = self._content_hash(item.content)
                if content_hash in self._content_hashes:
                    existing_id = self._content_hashes[content_hash]
                    # Update importance if duplicate has higher importance
                    if existing_id in self._items:
                        existing = self._items[existing_id]
                        if item.importance > existing.importance:
                            existing.importance = item.importance
                            existing.timestamp = item.timestamp
                        logger.debug(f"Deduplicated item: {item.id} -> {existing_id}")
                        continue

                self._content_hashes[content_hash] = item.id

            # Add to storage
            self._items[item.id] = item

        # Evict if over capacity
        self._evict_if_needed()

    def clear(self) -> None:
        """Clear all items from the buffer."""
        self._items.clear()
        self._content_hashes.clear()

    def size(self) -> int:
        """Get the number of items in the buffer."""
        return len(self._items)

    def _get_all_items(self) -> list[MemoryItem]:
        """Get all items in the buffer.

        Used internally for compression.

        Returns:
            List of all items
        """
        return list(self._items.values())

    def trim_to(self, count: int) -> None:
        """Trim buffer to keep only the most recent items.

        Args:
            count: Number of items to keep
        """
        if len(self._items) <= count:
            return

        # Keep the most recent items (last in OrderedDict)
        items_to_remove = len(self._items) - count
        for _ in range(items_to_remove):
            oldest_id = next(iter(self._items))
            removed = self._items.pop(oldest_id)
            content_hash = self._content_hash(removed.content)
            self._content_hashes.pop(content_hash, None)

        logger.debug(f"Trimmed buffer to {count} items")

    def get_by_step(self, step_index: int) -> list[MemoryItem]:
        """Get all items from a specific step.

        Args:
            step_index: Step index to filter by

        Returns:
            List of items from that step
        """
        return [
            item for item in self._items.values()
            if item.step_index == step_index
        ]

    def update_importance(
        self,
        item_id: str,
        new_importance: float,
    ) -> bool:
        """Update the importance of an item.

        Args:
            item_id: ID of the item to update
            new_importance: New importance value (0.0 to 1.0)

        Returns:
            True if item was found and updated
        """
        if item_id not in self._items:
            return False

        self._items[item_id].importance = max(0.0, min(1.0, new_importance))
        return True

    def get_stats(self) -> dict[str, int]:
        """Get buffer statistics.

        Returns:
            Dictionary with buffer stats
        """
        return {
            "total_items": len(self._items),
            "capacity": self.capacity,
            "unique_hashes": len(self._content_hashes),
            "utilization_percent": int(100 * len(self._items) / self.capacity),
        }
