"""
Base expert interface and registry for Agent-MoE.

All experts must inherit from BaseExpert and implement the generate method.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Optional, Type

from agent_moe.core.types import AgentState, ExpertConfig, ExpertOutput, ExpertType
from agent_moe.tools.llm_client import LLMClient

logger = logging.getLogger(__name__)


class BaseExpert(ABC):
    """Abstract base class for all experts.

    Each expert implements a specific reasoning strategy and must
    return structured ExpertOutput from the generate method.
    """

    # Expert type identifier (must be set by subclasses)
    expert_type: ExpertType

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        config: Optional[ExpertConfig] = None,
    ):
        """Initialize the expert.

        Args:
            llm_client: LLM client for generation
            config: Expert configuration
        """
        if llm_client is None:
            from agent_moe.tools.llm_client import create_llm_client

            llm_client = create_llm_client()

        self.llm_client = llm_client
        self.config = config or ExpertConfig()

    @abstractmethod
    def generate(self, state: AgentState) -> ExpertOutput:
        """Generate a response for the given state.

        Args:
            state: Current agent state with query, scratchpad, trajectory, and memory

        Returns:
            ExpertOutput with final answer and metadata
        """
        pass

    def _create_context(self, state: AgentState) -> str:
        """Create context string from agent state.

        Args:
            state: Agent state to extract context from

        Returns:
            Formatted context string
        """
        parts: list[str] = []

        # Add query
        parts.append(f"Query: {state.query}")

        # Add memory context
        if state.memory.summary:
            parts.append(f"\nBackground: {state.memory.summary}")

        if state.memory.items:
            parts.append("\nRelevant Information:")
            for item in state.memory.items[:5]:
                parts.append(f"- {item.content[:200]}")

        # Add scratchpad if present
        if state.scratchpad:
            parts.append(f"\nPrevious Reasoning:\n{state.scratchpad[-500:]}")

        return "\n".join(parts)

    def _track_metadata(
        self,
        start_time: float,
        token_count: int = 0,
        estimated_cost: float = 0.0,
        model: str = "",
    ) -> dict[str, Any]:
        """Create metadata dictionary with timing and cost info.

        Args:
            start_time: Start time of generation
            token_count: Total tokens used
            estimated_cost: Estimated cost
            model: Model name

        Returns:
            Metadata dictionary
        """
        return {
            "expert_type": self.expert_type.value,
            "latency_ms": (time.time() - start_time) * 1000,
            "total_tokens": token_count,
            "estimated_cost": estimated_cost,
            "model": model,
        }


class ExpertRegistry:
    """Registry for expert implementations.

    Provides factory methods for creating experts by type.
    """

    _experts: dict[ExpertType, Type[BaseExpert]] = {}

    @classmethod
    def register(cls, expert_type: ExpertType):
        """Decorator to register an expert class.

        Args:
            expert_type: The expert type to register

        Returns:
            Decorator function
        """

        def decorator(expert_cls: Type[BaseExpert]) -> Type[BaseExpert]:
            expert_cls.expert_type = expert_type
            cls._experts[expert_type] = expert_cls
            return expert_cls

        return decorator

    @classmethod
    def get(cls, expert_type: ExpertType) -> Optional[Type[BaseExpert]]:
        """Get expert class by type.

        Args:
            expert_type: Expert type to get

        Returns:
            Expert class or None
        """
        return cls._experts.get(expert_type)

    @classmethod
    def create(
        cls,
        expert_type: ExpertType,
        llm_client: Optional[LLMClient] = None,
        config: Optional[ExpertConfig] = None,
    ) -> BaseExpert:
        """Create an expert instance by type.

        Args:
            expert_type: Type of expert to create
            llm_client: LLM client to use
            config: Expert configuration

        Returns:
            Expert instance

        Raises:
            ValueError: If expert type is not registered
        """
        expert_cls = cls._experts.get(expert_type)
        if expert_cls is None:
            raise ValueError(f"Unknown expert type: {expert_type}")

        return expert_cls(llm_client=llm_client, config=config)

    @classmethod
    def create_all(
        cls,
        llm_client: Optional[LLMClient] = None,
        config: Optional[ExpertConfig] = None,
    ) -> dict[ExpertType, BaseExpert]:
        """Create all registered experts.

        Args:
            llm_client: LLM client to use
            config: Expert configuration

        Returns:
            Dictionary mapping expert types to instances
        """
        return {
            expert_type: expert_cls(llm_client=llm_client, config=config)
            for expert_type, expert_cls in cls._experts.items()
        }

    @classmethod
    def list_types(cls) -> list[ExpertType]:
        """List all registered expert types.

        Returns:
            List of registered expert types
        """
        return list(cls._experts.keys())


def create_expert_pool(
    expert_types: Optional[list[ExpertType]] = None,
    llm_client: Optional[LLMClient] = None,
    config: Optional[ExpertConfig] = None,
) -> dict[ExpertType, BaseExpert]:
    """Create a pool of experts.

    Args:
        expert_types: Types of experts to create (all if None)
        llm_client: Shared LLM client
        config: Expert configuration

    Returns:
        Dictionary of expert instances
    """
    if expert_types is None:
        return ExpertRegistry.create_all(llm_client=llm_client, config=config)

    return {
        expert_type: ExpertRegistry.create(
            expert_type,
            llm_client=llm_client,
            config=config,
        )
        for expert_type in expert_types
    }
