"""
Core typed contracts for Agent-MoE.

All inter-module communication uses these dataclasses. No raw dict protocols
across modules are allowed.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


# =============================================================================
# Enums
# =============================================================================


class ExpertType(str, Enum):
    """Enumeration of available expert types."""

    COT = "cot"
    DEBATE = "debate"
    REACT = "react"
    REFLEXION = "reflexion"
    WEBSEARCH = "websearch"
    CODETESTING = "codetesting"
    EARLY_EXIT = "early_exit"
    ENSEMBLE = "ensemble"


class MemoryLayer(str, Enum):
    """Memory layer identifiers (Plan A architecture)."""

    L0_WORKING = "l0_working"  # Scratchpad + trajectory
    L1_EPISODIC = "l1_episodic"  # Append-only task memory
    L2_COMPRESSED = "l2_compressed"  # Structured task-level summary
    L4_CACHE = "l4_cache"  # Tool/embedding cache


class TrainingMode(str, Enum):
    """Training mode for the router."""

    OFFLINE_SUPERVISED = "offline_supervised"
    REINFORCE = "reinforce"
    PPO = "ppo"  # Interface stub only


# =============================================================================
# Tool and Observation Types
# =============================================================================


@dataclass
class ToolCall:
    """Represents a single tool invocation by an expert.

    Attributes:
        tool_name: Name of the tool being called
        arguments: Arguments passed to the tool
        call_id: Unique identifier for this call
        timestamp: Unix timestamp of the call
    """

    tool_name: str
    arguments: dict[str, Any]
    call_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "call_id": self.call_id,
            "timestamp": self.timestamp,
        }


@dataclass
class ToolResult:
    """Result from a tool execution.

    Attributes:
        call_id: ID of the original tool call
        output: The output from the tool
        success: Whether the tool execution succeeded
        error: Error message if failed
        latency_ms: Execution time in milliseconds
    """

    call_id: str
    output: str
    success: bool = True
    error: Optional[str] = None
    latency_ms: float = 0.0


# =============================================================================
# Memory Types
# =============================================================================


@dataclass
class MemoryItem:
    """A single item in the memory system.

    Attributes:
        id: Unique identifier
        content: The actual content stored
        layer: Which memory layer this belongs to
        importance: Importance score (0.0 to 1.0)
        timestamp: When this item was created
        task_id: Associated task identifier
        step_index: Which step this was created at
        ttl: Time-to-live in seconds (None = no expiry)
        metadata: Additional metadata
    """

    id: str
    content: str
    layer: MemoryLayer
    importance: float = 0.5
    timestamp: float = field(default_factory=time.time)
    task_id: str = ""
    step_index: int = 0
    ttl: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_expired(self, current_time: Optional[float] = None) -> bool:
        """Check if this memory item has expired."""
        if self.ttl is None:
            return False
        current_time = current_time or time.time()
        return (current_time - self.timestamp) > self.ttl

    @staticmethod
    def generate_id() -> str:
        """Generate a unique memory item ID."""
        return f"mem_{uuid.uuid4().hex[:12]}"


@dataclass
class MemoryView:
    """A view of memory provided to the agent state.

    This is what gets passed to experts and the router. It contains
    retrieved items and optional summary from compressed memory.

    Attributes:
        items: Retrieved memory items (L1 episodic)
        summary: Compressed summary (L2)
        total_items_in_buffer: Total items in L1 buffer
        char_budget_used: Characters used in this view
        retrieved_ids: IDs of items that were retrieved
        compression_triggered: Whether compression occurred
    """

    items: list[MemoryItem] = field(default_factory=list)
    summary: Optional[str] = None
    total_items_in_buffer: int = 0
    char_budget_used: int = 0
    retrieved_ids: list[str] = field(default_factory=list)
    compression_triggered: bool = False

    def to_text(self, max_chars: int = 4000) -> str:
        """Convert memory view to text for embedding/prompting.

        Args:
            max_chars: Maximum characters to return

        Returns:
            Text representation of memory
        """
        parts: list[str] = []

        # Summary comes first (highest priority in truncation)
        if self.summary:
            parts.append(f"[Summary] {self.summary}")

        # Then items by importance (descending)
        sorted_items = sorted(self.items, key=lambda x: x.importance, reverse=True)
        for item in sorted_items:
            parts.append(f"[Memory:{item.id}] {item.content}")

        text = "\n".join(parts)
        if len(text) > max_chars:
            text = text[:max_chars] + "...[truncated]"
        return text


# =============================================================================
# Step and Trajectory Types
# =============================================================================


@dataclass
class StepRecord:
    """Record of a single step in the agent trajectory.

    Attributes:
        step_index: Index of this step (0-based)
        expert_type: Which expert was selected
        expert_output: Output from the expert
        route_decision: Routing decision that led to this step
        memory_view: Memory state at this step
        reward: Reward received (if available)
        timestamp: When this step occurred
    """

    step_index: int
    expert_type: ExpertType
    expert_output: "ExpertOutput"
    route_decision: "RouteDecision"
    memory_view: MemoryView
    reward: Optional[float] = None
    timestamp: float = field(default_factory=time.time)


# =============================================================================
# Agent State
# =============================================================================


@dataclass
class AgentState:
    """The current state of the agent.

    This is the primary data structure passed between components.

    Attributes:
        query: The original user query
        scratchpad: L0 working memory (accumulated reasoning)
        trajectory: List of past steps
        memory: Current memory view (populated by memory system)
        task_id: Unique identifier for this task
        meta: Additional metadata (tokens used, model info, etc.)
    """

    query: str
    scratchpad: str = ""
    trajectory: list[StepRecord] = field(default_factory=list)
    memory: MemoryView = field(default_factory=MemoryView)
    task_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def current_step(self) -> int:
        """Get the current step number."""
        return len(self.trajectory)

    @property
    def last_output(self) -> Optional["ExpertOutput"]:
        """Get the output from the last step, if any."""
        if self.trajectory:
            return self.trajectory[-1].expert_output
        return None

    def append_to_scratchpad(self, text: str) -> None:
        """Append text to the scratchpad with newline."""
        if self.scratchpad:
            self.scratchpad = f"{self.scratchpad}\n{text}"
        else:
            self.scratchpad = text


# =============================================================================
# Expert Output
# =============================================================================


@dataclass
class ExpertOutput:
    """Output from an expert.

    Attributes:
        final_answer: The answer produced by the expert
        scratchpad: Intermediate reasoning (if any)
        tool_calls: List of tool calls made
        observations: Observations from tool results
        metadata: Metadata (tokens, latency, model, estimated cost)
        error: Error message if the expert failed
    """

    final_answer: str
    scratchpad: Optional[str] = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    observations: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    @property
    def is_success(self) -> bool:
        """Check if the expert completed successfully."""
        return self.error is None

    @property
    def token_count(self) -> int:
        """Get total token count from metadata."""
        return self.metadata.get("total_tokens", 0)

    @property
    def estimated_cost(self) -> float:
        """Get estimated cost from metadata."""
        return self.metadata.get("estimated_cost", 0.0)

    @property
    def latency_ms(self) -> float:
        """Get latency in milliseconds from metadata."""
        return self.metadata.get("latency_ms", 0.0)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "final_answer": self.final_answer,
            "scratchpad": self.scratchpad,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "observations": self.observations,
            "metadata": self.metadata,
            "error": self.error,
        }


# =============================================================================
# Routing Types
# =============================================================================


@dataclass
class RouteDecision:
    """Decision from the router.

    Attributes:
        topk_indices: Indices of selected experts
        topk_probs: Probabilities for selected experts
        logits_full: Full logits for all experts
        probs_full: Full probabilities for all experts
        expert_names: Names of selected experts
        aux_loss: Auxiliary loss (load balancing, entropy regularizer)
        noise_scale: Noise scale used (0 if eval mode)
    """

    topk_indices: list[int]
    topk_probs: list[float]
    logits_full: list[float]
    probs_full: list[float]
    expert_names: list[str] = field(default_factory=list)
    aux_loss: Optional[float] = None
    noise_scale: float = 0.0

    @property
    def top_expert_idx(self) -> int:
        """Get the index of the top expert."""
        return self.topk_indices[0] if self.topk_indices else 0

    @property
    def top_expert_prob(self) -> float:
        """Get the probability of the top expert."""
        return self.topk_probs[0] if self.topk_probs else 0.0

    @property
    def is_multi_expert(self) -> bool:
        """Check if multiple experts were selected."""
        return len(self.topk_indices) > 1


# =============================================================================
# Configuration Types
# =============================================================================


@dataclass
class LLMConfig:
    """Configuration for the LLM client.

    Attributes:
        model_name: Name of the model (default: gpt-5-mini)
        api_base: Base URL for the API (from env if not set)
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        timeout: Request timeout in seconds
        retry_attempts: Number of retry attempts
    """

    model_name: str = "gpt-5-mini"
    api_base: Optional[str] = None  # Use env var if None
    temperature: float = 0.7
    max_tokens: int = 2048
    timeout: float = 60.0
    retry_attempts: int = 3


@dataclass
class EmbedderConfig:
    """Configuration for the state embedder.

    Attributes:
        model_name: Sentence-transformers model name
        max_seq_length: Maximum sequence length
        device: Device to use (cpu/cuda)
        cache_dir: Directory for embedding cache
        max_trajectory_steps: Max steps to include from trajectory
        max_memory_items: Max memory items to include
        max_char_budget: Maximum characters for embedding input
    """

    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    max_seq_length: int = 512
    device: str = "cpu"
    cache_dir: str = ".cache/embeddings"
    max_trajectory_steps: int = 5
    max_memory_items: int = 10
    max_char_budget: int = 4000


@dataclass
class RouterConfig:
    """Configuration for the router.

    Attributes:
        num_experts: Number of experts in the pool
        embedding_dim: Dimension of state embeddings
        top_k: Number of experts to select
        noise_std_init: Initial noise standard deviation
        noise_enabled: Whether noise is enabled during training
        load_balance_weight: Weight for load balancing loss
        entropy_reg_weight: Weight for entropy regularization
    """

    num_experts: int = 8
    embedding_dim: int = 384  # all-MiniLM-L6-v2 default
    top_k: int = 1
    noise_std_init: float = 0.1
    noise_enabled: bool = True
    load_balance_weight: float = 0.01
    entropy_reg_weight: float = 0.001


@dataclass
class MemoryConfig:
    """Configuration for the memory subsystem.

    Attributes:
        l1_capacity: Maximum items in L1 episodic buffer
        l1_default_ttl: Default TTL for L1 items (None = no expiry)
        l2_trigger_threshold: Item count to trigger compression
        char_budget: Character budget for memory view
        item_budget: Item count budget for memory view
        compression_target_chars: Target chars after compression
        enable_dedup: Whether to deduplicate items
        importance_decay: Decay factor for importance over time
        retrieval_top_k: Default k for memory retrieval
    """

    l1_capacity: int = 100
    l1_default_ttl: Optional[float] = None
    l2_trigger_threshold: int = 50
    char_budget: int = 4000
    item_budget: int = 20
    compression_target_chars: int = 1000
    enable_dedup: bool = True
    importance_decay: float = 0.95
    retrieval_top_k: int = 10


@dataclass
class ExpertConfig:
    """Configuration for expert execution.

    Attributes:
        max_reasoning_steps: Max steps for iterative experts
        web_search_enabled: Whether web search is enabled
        code_sandbox_enabled: Whether code sandbox is enabled
        code_sandbox_timeout: Timeout for code execution
        debate_num_rounds: Number of debate rounds
        ensemble_size: Size for ensemble expert
    """

    max_reasoning_steps: int = 5
    web_search_enabled: bool = False  # Disabled by default in V0
    code_sandbox_enabled: bool = True
    code_sandbox_timeout: float = 30.0
    debate_num_rounds: int = 2
    ensemble_size: int = 3


@dataclass
class TrainConfig:
    """Configuration for training.

    Attributes:
        mode: Training mode (offline_supervised, reinforce, ppo)
        learning_rate: Learning rate
        batch_size: Batch size
        num_epochs: Number of training epochs
        lambda_cost: Cost penalty coefficient
        mu_verbosity: Verbosity penalty coefficient
        early_exit_bonus: Bonus for early exit
        soft_labels: Whether to use soft labels (top-2)
        gradient_clip: Gradient clipping value
        seed: Random seed for reproducibility
    """

    mode: TrainingMode = TrainingMode.OFFLINE_SUPERVISED
    learning_rate: float = 1e-4
    batch_size: int = 32
    num_epochs: int = 10
    lambda_cost: float = 0.1
    mu_verbosity: float = 0.01
    early_exit_bonus: float = 0.1
    soft_labels: bool = True
    gradient_clip: float = 1.0
    seed: int = 42


@dataclass
class EvalConfig:
    """Configuration for evaluation.

    Attributes:
        dataset_name: Name of the dataset (gsm8k, hotpotqa)
        split: Dataset split (train, validation, test)
        num_samples: Number of samples to evaluate (None = all)
        batch_size: Batch size for async inference
        concurrency_limit: Max concurrent requests
        cache_results: Whether to cache results
        deterministic: Whether to use deterministic settings
        seed: Random seed
    """

    dataset_name: str = "gsm8k"
    split: str = "test"
    num_samples: Optional[int] = None
    batch_size: int = 10
    concurrency_limit: int = 5
    cache_results: bool = True
    deterministic: bool = True
    seed: int = 42


@dataclass
class EngineConfig:
    """Main configuration for the agent engine.

    Attributes:
        max_steps: Maximum steps per task
        llm: LLM configuration
        embedder: Embedder configuration
        router: Router configuration
        memory: Memory configuration
        expert: Expert configuration
        train: Training configuration
        eval: Evaluation configuration
    """

    max_steps: int = 10
    llm: LLMConfig = field(default_factory=LLMConfig)
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    expert: ExpertConfig = field(default_factory=ExpertConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EngineConfig":
        """Create EngineConfig from a dictionary."""
        return cls(
            max_steps=data.get("max_steps", 10),
            llm=LLMConfig(**data.get("llm", {})),
            embedder=EmbedderConfig(**data.get("embedder", {})),
            router=RouterConfig(**data.get("router", {})),
            memory=MemoryConfig(**data.get("memory", {})),
            expert=ExpertConfig(**data.get("expert", {})),
            train=TrainConfig(**data.get("train", {})),
            eval=EvalConfig(**data.get("eval", {})),
        )


# =============================================================================
# Training Data Types
# =============================================================================


@dataclass
class TrainingSample:
    """A single training sample for router learning.

    Attributes:
        state: The agent state
        state_embedding: Pre-computed state embedding
        expert_outputs: Outputs from each expert (indexed by expert type)
        correctness_scores: Correctness scores per expert
        cost_scores: Cost scores per expert
        verbosity_scores: Verbosity scores per expert
        rewards: Computed rewards per expert
        target_expert: Target expert index (for supervised)
        soft_targets: Soft target distribution (for soft labels)
    """

    state: AgentState
    state_embedding: Optional[list[float]] = None
    expert_outputs: dict[ExpertType, ExpertOutput] = field(default_factory=dict)
    correctness_scores: dict[ExpertType, float] = field(default_factory=dict)
    cost_scores: dict[ExpertType, float] = field(default_factory=dict)
    verbosity_scores: dict[ExpertType, float] = field(default_factory=dict)
    rewards: dict[ExpertType, float] = field(default_factory=dict)
    target_expert: Optional[int] = None
    soft_targets: Optional[list[float]] = None


@dataclass
class EvalSample:
    """A single evaluation sample with results.

    Attributes:
        sample_id: Unique identifier
        query: Original query
        ground_truth: Ground truth answer
        predicted_answer: Model's predicted answer
        chosen_experts: List of chosen expert types
        route_probs: Routing probabilities
        memory_stats: Memory statistics
        total_cost: Total estimated cost
        metric_score: Score from the metric
        trajectory: Full trajectory
    """

    sample_id: str
    query: str
    ground_truth: str
    predicted_answer: str
    chosen_experts: list[ExpertType] = field(default_factory=list)
    route_probs: list[float] = field(default_factory=list)
    memory_stats: dict[str, Any] = field(default_factory=dict)
    total_cost: float = 0.0
    metric_score: float = 0.0
    trajectory: list[StepRecord] = field(default_factory=list)


# =============================================================================
# Utility Functions
# =============================================================================


def create_default_config() -> EngineConfig:
    """Create a default engine configuration."""
    return EngineConfig()


def expert_type_to_index(expert_type: ExpertType) -> int:
    """Convert expert type to index."""
    return list(ExpertType).index(expert_type)


def index_to_expert_type(index: int) -> ExpertType:
    """Convert index to expert type."""
    return list(ExpertType)[index]
