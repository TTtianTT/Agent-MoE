"""
Agent-MoE: Automated Agentic Architecture Search via Sparse Mixture-of-Experts.

A modular framework for multi-expert agent routing with memory-augmented reasoning.
"""

__version__ = "0.1.0"
__author__ = "Agent-MoE Team"

from agent_moe.core.types import (
    AgentState,
    ExpertOutput,
    RouteDecision,
    EngineConfig,
    MemoryView,
)

__all__ = [
    "AgentState",
    "ExpertOutput",
    "RouteDecision",
    "EngineConfig",
    "MemoryView",
]
