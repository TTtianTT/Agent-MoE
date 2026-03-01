"""
Noisy Top-K Router for Agent-MoE.

Routes agent states to experts using learnable expert embeddings
with optional training-time noise for exploration.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from agent_moe.core.types import (
    ExpertType,
    RouteDecision,
    RouterConfig,
)

logger = logging.getLogger(__name__)


class NoisyTopKRouter(nn.Module):
    """Noisy Top-K Router for expert selection.

    Routes input state embeddings to K experts using dot-product similarity
    with learnable expert embeddings. Includes optional Gaussian noise during
    training for exploration.

    Attributes:
        num_experts: Number of available experts
        embedding_dim: Dimension of state embeddings
        top_k: Number of experts to select
        expert_embeddings: Learnable expert embedding matrix
        noise_scale: Learnable noise scale parameter
    """

    def __init__(
        self,
        config: Optional[RouterConfig] = None,
        expert_names: Optional[list[str]] = None,
    ):
        """Initialize the router.

        Args:
            config: Router configuration
            expert_names: Optional list of expert names (uses ExpertType if not provided)
        """
        super().__init__()

        self.config = config or RouterConfig()
        self.num_experts = self.config.num_experts
        self.embedding_dim = self.config.embedding_dim
        self.top_k = self.config.top_k

        # Expert names
        if expert_names is not None:
            self.expert_names = expert_names
        else:
            self.expert_names = [e.value for e in ExpertType][: self.num_experts]

        # Learnable expert embeddings
        self.expert_embeddings = nn.Parameter(
            torch.randn(self.num_experts, self.embedding_dim)
            * (1.0 / math.sqrt(self.embedding_dim))
        )

        # Learnable noise scale (softplus to ensure positive)
        self._noise_scale_raw = nn.Parameter(
            torch.tensor(math.log(math.exp(self.config.noise_std_init) - 1))
        )

        # Load balancing: track expert usage
        self.register_buffer(
            "expert_usage",
            torch.zeros(self.num_experts),
        )
        self.register_buffer("total_routes", torch.tensor(0.0))

    @property
    def noise_scale(self) -> torch.Tensor:
        """Get the current noise scale (always positive via softplus)."""
        return F.softplus(self._noise_scale_raw)

    def forward(
        self,
        h_x: torch.Tensor,
        temperature: float = 1.0,
    ) -> RouteDecision:
        """Route state embedding to experts.

        Args:
            h_x: State embedding tensor of shape (embedding_dim,) or (batch, embedding_dim)
            temperature: Softmax temperature for probability computation

        Returns:
            RouteDecision with selected experts and probabilities
        """
        # Handle single input
        is_single = h_x.dim() == 1
        if is_single:
            h_x = h_x.unsqueeze(0)

        batch_size = h_x.shape[0]

        # Normalize embeddings for cosine similarity
        h_x_norm = F.normalize(h_x, p=2, dim=-1)
        expert_norm = F.normalize(self.expert_embeddings, p=2, dim=-1)

        # Compute logits via dot product
        logits = torch.matmul(h_x_norm, expert_norm.T)  # (batch, num_experts)

        # Add noise during training
        if self.training and self.config.noise_enabled:
            noise = torch.randn_like(logits) * self.noise_scale
            noisy_logits = logits + noise
        else:
            noisy_logits = logits

        # Compute probabilities
        probs = F.softmax(noisy_logits / temperature, dim=-1)

        # Top-K selection
        topk_probs, topk_indices = torch.topk(probs, k=self.top_k, dim=-1)

        # Renormalize top-k probs
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)

        # Update usage statistics
        if self.training:
            for idx in topk_indices.view(-1):
                self.expert_usage[idx] += 1
            self.total_routes += batch_size

        # Compute auxiliary loss
        aux_loss = self._compute_aux_loss(probs, topk_indices)

        # Build result
        if is_single:
            result = RouteDecision(
                topk_indices=topk_indices[0].tolist(),
                topk_probs=topk_probs[0].tolist(),
                logits_full=logits[0].tolist(),
                probs_full=probs[0].tolist(),
                expert_names=[self.expert_names[i] for i in topk_indices[0].tolist()],
                aux_loss=aux_loss.item() if aux_loss is not None else None,
                noise_scale=self.noise_scale.item() if self.training else 0.0,
            )
        else:
            # Batch mode: return first sample's decision
            # (full batch handling in training code)
            result = RouteDecision(
                topk_indices=topk_indices[0].tolist(),
                topk_probs=topk_probs[0].tolist(),
                logits_full=logits[0].tolist(),
                probs_full=probs[0].tolist(),
                expert_names=[self.expert_names[i] for i in topk_indices[0].tolist()],
                aux_loss=aux_loss.item() if aux_loss is not None else None,
                noise_scale=self.noise_scale.item() if self.training else 0.0,
            )

        return result

    def _compute_aux_loss(
        self,
        probs: torch.Tensor,
        topk_indices: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Compute auxiliary loss for load balancing and entropy regularization.

        Args:
            probs: Full probability distribution (batch, num_experts)
            topk_indices: Selected expert indices (batch, top_k)

        Returns:
            Auxiliary loss tensor
        """
        if not self.training:
            return None

        batch_size = probs.shape[0]
        aux_loss = torch.tensor(0.0, device=probs.device)

        # Load balancing loss: encourage uniform expert usage
        if self.config.load_balance_weight > 0:
            # Compute expert load (fraction of samples routed to each expert)
            expert_load = probs.mean(dim=0)  # (num_experts,)
            # Target is uniform: 1/num_experts
            target_load = 1.0 / self.num_experts
            # MSE from uniform
            load_balance_loss = ((expert_load - target_load) ** 2).sum()
            aux_loss = aux_loss + self.config.load_balance_weight * load_balance_loss

        # Entropy regularization: encourage confident routing
        if self.config.entropy_reg_weight > 0:
            # Negative entropy (minimize to increase confidence)
            entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1).mean()
            # We want lower entropy = more confident, so add positive weight
            aux_loss = aux_loss + self.config.entropy_reg_weight * entropy

        return aux_loss

    def get_expert_usage_stats(self) -> dict[str, float]:
        """Get expert usage statistics.

        Returns:
            Dictionary mapping expert names to usage fractions
        """
        if self.total_routes == 0:
            return {name: 0.0 for name in self.expert_names}

        usage_fracs = self.expert_usage / self.total_routes
        return {
            name: usage_fracs[i].item()
            for i, name in enumerate(self.expert_names)
        }

    def reset_usage_stats(self) -> None:
        """Reset expert usage statistics."""
        self.expert_usage.zero_()
        self.total_routes.zero_()

    def get_expert_similarities(self) -> torch.Tensor:
        """Get pairwise similarities between expert embeddings.

        Returns:
            Similarity matrix of shape (num_experts, num_experts)
        """
        expert_norm = F.normalize(self.expert_embeddings, p=2, dim=-1)
        return torch.matmul(expert_norm, expert_norm.T)

    def route_batch(
        self,
        h_x: torch.Tensor,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Route a batch of state embeddings (for training).

        Args:
            h_x: State embeddings of shape (batch, embedding_dim)
            temperature: Softmax temperature

        Returns:
            Tuple of (topk_indices, topk_probs, full_probs, aux_loss)
        """
        # Normalize
        h_x_norm = F.normalize(h_x, p=2, dim=-1)
        expert_norm = F.normalize(self.expert_embeddings, p=2, dim=-1)

        # Logits
        logits = torch.matmul(h_x_norm, expert_norm.T)

        # Add noise
        if self.training and self.config.noise_enabled:
            noise = torch.randn_like(logits) * self.noise_scale
            noisy_logits = logits + noise
        else:
            noisy_logits = logits

        # Probabilities
        probs = F.softmax(noisy_logits / temperature, dim=-1)

        # Top-K
        topk_probs, topk_indices = torch.topk(probs, k=self.top_k, dim=-1)
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)

        # Auxiliary loss
        aux_loss = self._compute_aux_loss(probs, topk_indices)

        return topk_indices, topk_probs, probs, aux_loss


class RouterWithGating(NoisyTopKRouter):
    """Router with additional gating mechanism.

    Extends the base router with a learned gating network that
    can modulate expert selection based on task characteristics.
    """

    def __init__(
        self,
        config: Optional[RouterConfig] = None,
        expert_names: Optional[list[str]] = None,
        gate_hidden_dim: int = 128,
    ):
        """Initialize the gated router.

        Args:
            config: Router configuration
            expert_names: Optional expert names
            gate_hidden_dim: Hidden dimension for gating network
        """
        super().__init__(config=config, expert_names=expert_names)

        # Gating network
        self.gate = nn.Sequential(
            nn.Linear(self.embedding_dim, gate_hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(gate_hidden_dim, self.num_experts),
        )

    def forward(
        self,
        h_x: torch.Tensor,
        temperature: float = 1.0,
    ) -> RouteDecision:
        """Route with gating.

        Args:
            h_x: State embedding
            temperature: Softmax temperature

        Returns:
            RouteDecision with gated expert selection
        """
        # Handle single input
        is_single = h_x.dim() == 1
        if is_single:
            h_x = h_x.unsqueeze(0)

        # Compute base similarity logits
        h_x_norm = F.normalize(h_x, p=2, dim=-1)
        expert_norm = F.normalize(self.expert_embeddings, p=2, dim=-1)
        sim_logits = torch.matmul(h_x_norm, expert_norm.T)

        # Compute gate logits
        gate_logits = self.gate(h_x)

        # Combine (average)
        logits = (sim_logits + gate_logits) / 2.0

        # Add noise
        if self.training and self.config.noise_enabled:
            noise = torch.randn_like(logits) * self.noise_scale
            logits = logits + noise

        # Probabilities and top-k
        probs = F.softmax(logits / temperature, dim=-1)
        topk_probs, topk_indices = torch.topk(probs, k=self.top_k, dim=-1)
        topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)

        # Auxiliary loss
        aux_loss = self._compute_aux_loss(probs, topk_indices)

        if is_single:
            return RouteDecision(
                topk_indices=topk_indices[0].tolist(),
                topk_probs=topk_probs[0].tolist(),
                logits_full=logits[0].tolist(),
                probs_full=probs[0].tolist(),
                expert_names=[self.expert_names[i] for i in topk_indices[0].tolist()],
                aux_loss=aux_loss.item() if aux_loss is not None else None,
                noise_scale=self.noise_scale.item() if self.training else 0.0,
            )

        return RouteDecision(
            topk_indices=topk_indices[0].tolist(),
            topk_probs=topk_probs[0].tolist(),
            logits_full=logits[0].tolist(),
            probs_full=probs[0].tolist(),
            expert_names=[self.expert_names[i] for i in topk_indices[0].tolist()],
            aux_loss=aux_loss.item() if aux_loss is not None else None,
            noise_scale=self.noise_scale.item() if self.training else 0.0,
        )


# =============================================================================
# Factory Function
# =============================================================================


def create_router(
    config: Optional[RouterConfig] = None,
    expert_names: Optional[list[str]] = None,
    use_gating: bool = False,
) -> NoisyTopKRouter:
    """Create a router instance.

    Args:
        config: Router configuration
        expert_names: Optional expert names
        use_gating: Whether to use gated router

    Returns:
        Router instance
    """
    if use_gating:
        return RouterWithGating(config=config, expert_names=expert_names)

    return NoisyTopKRouter(config=config, expert_names=expert_names)
