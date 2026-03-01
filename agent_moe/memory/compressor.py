"""
L2 Memory Compressor for Agent-MoE.

Compresses episodic memory into structured task-level summaries
when budget is exceeded or periodic trigger fires.
"""

from __future__ import annotations

import logging
from typing import Optional

from agent_moe.core.types import MemoryItem

logger = logging.getLogger(__name__)


class MemoryCompressor:
    """L2 Memory Compressor.

    Compresses a list of memory items into a structured summary.
    In V0, this uses a simple extractive approach. Future versions
    can use LLM-based abstractive summarization.
    """

    def __init__(
        self,
        target_chars: int = 1000,
        min_importance: float = 0.3,
        include_metadata: bool = True,
    ):
        """Initialize the compressor.

        Args:
            target_chars: Target character count for summary
            min_importance: Minimum importance to include in summary
            include_metadata: Whether to include metadata in summary
        """
        self.target_chars = target_chars
        self.min_importance = min_importance
        self.include_metadata = include_metadata

    def compress(
        self,
        items: list[MemoryItem],
        context: Optional[str] = None,
    ) -> str:
        """Compress memory items into a summary.

        Args:
            items: Memory items to compress
            context: Optional context (e.g., original query)

        Returns:
            Compressed summary string
        """
        if not items:
            return ""

        # Filter by importance
        important_items = [
            item for item in items
            if item.importance >= self.min_importance
        ]

        # Sort by importance and recency
        sorted_items = sorted(
            important_items,
            key=lambda x: (x.importance, x.timestamp),
            reverse=True,
        )

        # Build summary
        summary_parts: list[str] = []

        # Add context if provided
        if context:
            summary_parts.append(f"Context: {context[:200]}")

        # Add item summaries
        char_count = sum(len(p) for p in summary_parts)

        for item in sorted_items:
            # Create item summary
            item_summary = self._summarize_item(item)

            if char_count + len(item_summary) > self.target_chars:
                # Truncate if needed
                available = self.target_chars - char_count - 20
                if available > 50:
                    item_summary = item_summary[:available] + "..."
                    summary_parts.append(item_summary)
                break

            summary_parts.append(item_summary)
            char_count += len(item_summary)

        # Join with separators
        summary = "\n".join(summary_parts)

        logger.debug(
            f"Compressed {len(items)} items to {len(summary)} chars "
            f"(target: {self.target_chars})"
        )

        return summary

    def _summarize_item(self, item: MemoryItem) -> str:
        """Create a summary for a single item.

        Args:
            item: Memory item to summarize

        Returns:
            Item summary string
        """
        parts = []

        # Add step info if available
        if item.step_index > 0:
            parts.append(f"[Step {item.step_index}]")

        # Add importance indicator
        if item.importance >= 0.8:
            parts.append("[HIGH]")
        elif item.importance >= 0.5:
            parts.append("[MED]")

        # Add content (truncated)
        content = item.content
        if len(content) > 200:
            content = content[:200] + "..."
        parts.append(content)

        # Add metadata if enabled
        if self.include_metadata and item.metadata:
            expert_type = item.metadata.get("expert_type")
            if expert_type:
                parts.append(f"({expert_type})")

        return " ".join(parts)

    def compress_incremental(
        self,
        existing_summary: str,
        new_items: list[MemoryItem],
    ) -> str:
        """Incrementally update an existing summary with new items.

        Args:
            existing_summary: Current summary
            new_items: New items to incorporate

        Returns:
            Updated summary
        """
        if not new_items:
            return existing_summary

        # Compress new items
        new_summary = self.compress(new_items)

        if not existing_summary:
            return new_summary

        # Combine summaries with budget enforcement
        combined = f"{existing_summary}\n---\n{new_summary}"

        if len(combined) > self.target_chars:
            # Truncate existing summary to make room
            available = self.target_chars - len(new_summary) - 10
            if available > 100:
                combined = f"{existing_summary[:available]}...\n---\n{new_summary}"
            else:
                # New items take priority
                combined = new_summary[:self.target_chars]

        return combined

    def extract_key_points(
        self,
        items: list[MemoryItem],
        max_points: int = 5,
    ) -> list[str]:
        """Extract key points from memory items.

        Args:
            items: Memory items to extract from
            max_points: Maximum number of points to extract

        Returns:
            List of key point strings
        """
        if not items:
            return []

        # Sort by importance
        sorted_items = sorted(
            items,
            key=lambda x: x.importance,
            reverse=True,
        )

        key_points: list[str] = []

        for item in sorted_items[:max_points]:
            # Extract first sentence or first N chars
            content = item.content.strip()
            first_sentence = content.split(".")[0]
            if len(first_sentence) > 100:
                first_sentence = first_sentence[:100] + "..."
            key_points.append(first_sentence)

        return key_points


class LLMMemoryCompressor(MemoryCompressor):
    """LLM-based memory compressor (for future use).

    Uses an LLM to generate abstractive summaries.
    """

    def __init__(
        self,
        target_chars: int = 1000,
        llm_client: Optional["LLMClient"] = None,
    ):
        """Initialize the LLM compressor.

        Args:
            target_chars: Target character count
            llm_client: LLM client for summarization
        """
        super().__init__(target_chars=target_chars)
        self._llm_client = llm_client

    def compress(
        self,
        items: list[MemoryItem],
        context: Optional[str] = None,
    ) -> str:
        """Compress using LLM if available, else fall back to extractive.

        Args:
            items: Memory items to compress
            context: Optional context

        Returns:
            Compressed summary
        """
        if self._llm_client is None:
            # Fall back to extractive compression
            return super().compress(items, context)

        # Build prompt for LLM
        items_text = "\n".join(
            f"- [{item.importance:.2f}] {item.content}"
            for item in items
        )

        prompt = f"""Summarize the following memory items into a concise summary
of at most {self.target_chars} characters. Focus on the most important information
and maintain chronological coherence.

Memory Items:
{items_text}

{"Context: " + context if context else ""}

Summary:"""

        try:
            from agent_moe.tools.llm_client import Message

            response = self._llm_client.chat(
                messages=[Message(role="user", content=prompt)],
                temperature=0.3,
                max_tokens=self.target_chars // 2,
            )

            if response.content:
                return response.content[:self.target_chars]

        except Exception as e:
            logger.warning(f"LLM compression failed: {e}, falling back to extractive")

        return super().compress(items, context)


# Type hint import
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent_moe.tools.llm_client import LLMClient
