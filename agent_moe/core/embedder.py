"""
State Embedder for Agent-MoE.

Embeds AgentState into a fixed-dimensional vector using sentence-transformers.
Supports embedding caching for reproducibility and cost control.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Optional

import torch

from agent_moe.core.types import AgentState, EmbedderConfig, MemoryView, StepRecord
from agent_moe.memory.cache import EmbeddingCache

logger = logging.getLogger(__name__)


class StateEmbedder:
    """Embeds AgentState into a fixed-dimensional vector.

    Uses sentence-transformers as the default backend with on-disk
    embedding cache for reproducibility.

    The state is serialized to text using a deterministic format with
    truncation to fit within the model's sequence length.
    """

    def __init__(
        self,
        config: Optional[EmbedderConfig] = None,
        cache: Optional[EmbeddingCache] = None,
    ):
        """Initialize the state embedder.

        Args:
            config: Embedder configuration
            cache: Optional embedding cache
        """
        self.config = config or EmbedderConfig()
        self._cache = cache

        # Lazy load the model
        self._model: Optional["SentenceTransformer"] = None
        self._embedding_dim: Optional[int] = None

    def _load_model(self) -> None:
        """Lazy load the sentence-transformers model."""
        if self._model is not None:
            return

        try:
            from sentence_transformers import SentenceTransformer

            logger.info(f"Loading embedding model: {self.config.model_name}")

            self._model = SentenceTransformer(
                self.config.model_name,
                device=self.config.device,
            )
            self._model.max_seq_length = self.config.max_seq_length

            # Get embedding dimension
            test_embedding = self._model.encode(["test"], convert_to_tensor=True)
            self._embedding_dim = test_embedding.shape[1]

            logger.info(
                f"Loaded model with embedding dim: {self._embedding_dim}, "
                f"max_seq_length: {self.config.max_seq_length}"
            )

        except ImportError:
            raise ImportError(
                "sentence-transformers is required for the default embedder. "
                "Install with: pip install sentence-transformers"
            )

    @property
    def embedding_dim(self) -> int:
        """Get the embedding dimension."""
        if self._embedding_dim is None:
            self._load_model()
        return self._embedding_dim  # type: ignore

    def state_to_text(self, state: AgentState) -> str:
        """Serialize AgentState to text for embedding.

        Uses deterministic tags and truncation to create a canonical
        text representation of the state.

        Format:
        [QUERY] <query>
        [SCRATCHPAD] <scratchpad (truncated)>
        [TRAJECTORY] <last N steps>
        [MEMORY] <memory items + summary>

        Args:
            state: Agent state to serialize

        Returns:
            Canonical text representation
        """
        parts: list[str] = []
        char_budget = self.config.max_char_budget
        chars_used = 0

        # Query (always included, highest priority)
        query_text = f"[QUERY] {state.query}"
        parts.append(query_text)
        chars_used += len(query_text)

        # Memory (second priority - summary first, then items)
        if state.memory.summary:
            summary_text = f"[SUMMARY] {state.memory.summary}"
            if chars_used + len(summary_text) < char_budget:
                parts.append(summary_text)
                chars_used += len(summary_text)

        # Memory items
        if state.memory.items:
            memory_parts: list[str] = ["[MEMORY]"]
            for item in state.memory.items[: self.config.max_memory_items]:
                item_text = f"- {item.content[:200]}"
                if chars_used + len(item_text) < char_budget - 500:
                    memory_parts.append(item_text)
                    chars_used += len(item_text)
                else:
                    break

            if len(memory_parts) > 1:
                parts.append("\n".join(memory_parts))

        # Trajectory (last N steps)
        if state.trajectory:
            trajectory_steps = state.trajectory[-self.config.max_trajectory_steps :]
            trajectory_parts: list[str] = ["[TRAJECTORY]"]

            for step in trajectory_steps:
                step_text = self._format_step(step)
                if chars_used + len(step_text) < char_budget - 200:
                    trajectory_parts.append(step_text)
                    chars_used += len(step_text)
                else:
                    break

            if len(trajectory_parts) > 1:
                parts.append("\n".join(trajectory_parts))

        # Scratchpad (lowest priority, fill remaining budget)
        if state.scratchpad:
            available = char_budget - chars_used - 50
            if available > 100:
                scratchpad_text = state.scratchpad[:available]
                if len(state.scratchpad) > available:
                    scratchpad_text += "..."
                parts.append(f"[SCRATCHPAD] {scratchpad_text}")

        text = "\n".join(parts)

        # Final truncation if needed
        if len(text) > char_budget:
            text = text[: char_budget - 3] + "..."

        return text

    def _format_step(self, step: StepRecord) -> str:
        """Format a step record for embedding.

        Args:
            step: Step record to format

        Returns:
            Formatted step text
        """
        parts = [f"Step {step.step_index}: {step.expert_type.value}"]

        if step.expert_output.final_answer:
            answer = step.expert_output.final_answer[:150]
            if len(step.expert_output.final_answer) > 150:
                answer += "..."
            parts.append(f"Answer: {answer}")

        if step.expert_output.observations:
            obs = step.expert_output.observations[0][:100]
            parts.append(f"Obs: {obs}")

        return " | ".join(parts)

    def _text_hash(self, text: str) -> str:
        """Generate hash for cache key."""
        return hashlib.sha256(text.encode()).hexdigest()[:32]

    def embed(
        self,
        state: AgentState,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Embed an agent state.

        Args:
            state: Agent state to embed
            use_cache: Whether to use embedding cache

        Returns:
            Embedding tensor of shape (embedding_dim,)
        """
        # Serialize state to text
        text = self.state_to_text(state)

        # Check cache
        if use_cache and self._cache is not None:
            cached = self._cache.get(text)
            if cached is not None:
                logger.debug("Embedding cache hit")
                return torch.tensor(cached, dtype=torch.float32)

        # Load model if needed
        self._load_model()

        # Generate embedding
        with torch.no_grad():
            embedding = self._model.encode(  # type: ignore
                [text],
                convert_to_tensor=True,
                normalize_embeddings=True,
            )

        embedding = embedding.squeeze(0)

        # Cache the result
        if use_cache and self._cache is not None:
            self._cache.set(
                text,
                embedding.tolist(),
                model=self.config.model_name,
            )

        return embedding

    def embed_batch(
        self,
        states: list[AgentState],
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Embed a batch of agent states.

        Args:
            states: List of agent states
            use_cache: Whether to use embedding cache

        Returns:
            Embedding tensor of shape (batch_size, embedding_dim)
        """
        if not states:
            return torch.empty(0, self.embedding_dim)

        # Serialize all states
        texts = [self.state_to_text(state) for state in states]

        # Check cache for each
        embeddings: list[Optional[torch.Tensor]] = [None] * len(texts)
        texts_to_embed: list[tuple[int, str]] = []

        if use_cache and self._cache is not None:
            for i, text in enumerate(texts):
                cached = self._cache.get(text)
                if cached is not None:
                    embeddings[i] = torch.tensor(cached, dtype=torch.float32)
                else:
                    texts_to_embed.append((i, text))
        else:
            texts_to_embed = list(enumerate(texts))

        # Embed uncached texts
        if texts_to_embed:
            self._load_model()

            uncached_texts = [t for _, t in texts_to_embed]
            with torch.no_grad():
                new_embeddings = self._model.encode(  # type: ignore
                    uncached_texts,
                    convert_to_tensor=True,
                    normalize_embeddings=True,
                )

            # Store in results and cache
            for j, (i, text) in enumerate(texts_to_embed):
                emb = new_embeddings[j]
                embeddings[i] = emb

                if use_cache and self._cache is not None:
                    self._cache.set(
                        text,
                        emb.tolist(),
                        model=self.config.model_name,
                    )

        # Stack all embeddings
        return torch.stack([e for e in embeddings if e is not None])

    def embed_text(
        self,
        text: str,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Embed raw text directly.

        Args:
            text: Text to embed
            use_cache: Whether to use cache

        Returns:
            Embedding tensor
        """
        # Check cache
        if use_cache and self._cache is not None:
            cached = self._cache.get(text)
            if cached is not None:
                return torch.tensor(cached, dtype=torch.float32)

        # Load model if needed
        self._load_model()

        # Generate embedding
        with torch.no_grad():
            embedding = self._model.encode(  # type: ignore
                [text],
                convert_to_tensor=True,
                normalize_embeddings=True,
            )

        embedding = embedding.squeeze(0)

        # Cache
        if use_cache and self._cache is not None:
            self._cache.set(text, embedding.tolist(), model=self.config.model_name)

        return embedding


# =============================================================================
# API Embedding Backend (optional, not default)
# =============================================================================


class APIStateEmbedder(StateEmbedder):
    """State embedder using external API for embeddings.

    Not the default in V0. Available for future use.
    """

    def __init__(
        self,
        config: Optional[EmbedderConfig] = None,
        cache: Optional[EmbeddingCache] = None,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
    ):
        """Initialize the API embedder.

        Args:
            config: Embedder configuration
            cache: Optional embedding cache
            api_key: API key (from env if not provided)
            api_base: API base URL
        """
        super().__init__(config=config, cache=cache)

        import os

        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.api_base = api_base or os.environ.get(
            "OPENAI_API_BASE", "https://api.openai.com/v1"
        )
        self._embedding_dim = 1536  # Default for text-embedding-ada-002

    def embed(
        self,
        state: AgentState,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Embed using API.

        Args:
            state: Agent state to embed
            use_cache: Whether to use cache

        Returns:
            Embedding tensor
        """
        text = self.state_to_text(state)

        # Check cache
        if use_cache and self._cache is not None:
            cached = self._cache.get(text)
            if cached is not None:
                return torch.tensor(cached, dtype=torch.float32)

        # Call API
        import httpx

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": "text-embedding-ada-002",
            "input": text[:8000],  # API limit
        }

        try:
            with httpx.Client(timeout=30.0) as client:
                response = client.post(
                    f"{self.api_base}/embeddings",
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()

            embedding = data["data"][0]["embedding"]

            # Cache
            if use_cache and self._cache is not None:
                self._cache.set(text, embedding, model="text-embedding-ada-002")

            return torch.tensor(embedding, dtype=torch.float32)

        except Exception as e:
            logger.error(f"API embedding failed: {e}")
            # Return zero vector on error
            return torch.zeros(self._embedding_dim)


# =============================================================================
# Factory Function
# =============================================================================


def create_embedder(
    config: Optional[EmbedderConfig] = None,
    use_api: bool = False,
    cache_dir: Optional[str] = None,
) -> StateEmbedder:
    """Create a state embedder.

    Args:
        config: Embedder configuration
        use_api: Whether to use API backend (not default)
        cache_dir: Directory for embedding cache

    Returns:
        Configured StateEmbedder
    """
    config = config or EmbedderConfig()

    # Create cache
    cache = EmbeddingCache(
        cache_dir=cache_dir or config.cache_dir,
    )

    if use_api:
        return APIStateEmbedder(config=config, cache=cache)

    return StateEmbedder(config=config, cache=cache)


# Type hints
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer
