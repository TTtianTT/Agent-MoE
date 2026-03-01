"""
REINFORCE Training for Agent-MoE (Optional Stub).

Policy gradient training using REINFORCE algorithm.
This is a stub implementation for V0 - full implementation in future versions.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F

from agent_moe.core.router import NoisyTopKRouter
from agent_moe.core.types import TrainConfig

logger = logging.getLogger(__name__)


# =============================================================================
# Trajectory Buffer
# =============================================================================


@dataclass
class Trajectory:
    """A trajectory for REINFORCE.

    Attributes:
        states: State embeddings at each step
        actions: Actions (expert indices) taken
        rewards: Rewards received
        log_probs: Log probabilities of actions
        values: Optional value estimates (for baseline)
    """

    states: list[torch.Tensor]
    actions: list[int]
    rewards: list[float]
    log_probs: list[torch.Tensor]
    values: Optional[list[float]] = None


class TrajectoryBuffer:
    """Buffer for storing trajectories."""

    def __init__(self, max_size: int = 1000):
        """Initialize buffer.

        Args:
            max_size: Maximum number of trajectories
        """
        self.max_size = max_size
        self.trajectories: list[Trajectory] = []

    def add(self, trajectory: Trajectory) -> None:
        """Add a trajectory to the buffer."""
        self.trajectories.append(trajectory)
        if len(self.trajectories) > self.max_size:
            self.trajectories.pop(0)

    def sample(self, batch_size: int) -> list[Trajectory]:
        """Sample trajectories from buffer."""
        return random.sample(
            self.trajectories,
            min(batch_size, len(self.trajectories)),
        )

    def clear(self) -> None:
        """Clear the buffer."""
        self.trajectories.clear()

    def __len__(self) -> int:
        return len(self.trajectories)


# =============================================================================
# REINFORCE Trainer (Stub)
# =============================================================================


class REINFORCETrainer:
    """REINFORCE policy gradient trainer.

    This is a stub implementation for V0. The full implementation will
    include proper advantage estimation, baseline subtraction, and
    entropy regularization.

    NOT the default training mode in V0.
    """

    def __init__(
        self,
        router: NoisyTopKRouter,
        config: Optional[TrainConfig] = None,
        device: str = "cpu",
        gamma: float = 0.99,
        entropy_coef: float = 0.01,
    ):
        """Initialize the trainer.

        Args:
            router: Router to train
            config: Training configuration
            device: Device to use
            gamma: Discount factor
            entropy_coef: Entropy regularization coefficient
        """
        self.router = router.to(device)
        self.config = config or TrainConfig()
        self.device = device
        self.gamma = gamma
        self.entropy_coef = entropy_coef

        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.router.parameters(),
            lr=self.config.learning_rate,
        )

        # Buffer
        self.buffer = TrajectoryBuffer()

        # Training state
        self.global_step = 0

        logger.warning(
            "REINFORCETrainer is a stub implementation in V0. "
            "Use OfflineSupervisedTrainer as the default."
        )

    def compute_returns(
        self,
        rewards: list[float],
        gamma: Optional[float] = None,
    ) -> torch.Tensor:
        """Compute discounted returns.

        Args:
            rewards: List of rewards
            gamma: Discount factor (uses instance default if None)

        Returns:
            Tensor of returns
        """
        gamma = gamma if gamma is not None else self.gamma
        returns: list[float] = []
        running_return = 0.0

        for r in reversed(rewards):
            running_return = r + gamma * running_return
            returns.insert(0, running_return)

        returns_tensor = torch.tensor(returns, dtype=torch.float32)

        # Normalize returns
        if len(returns) > 1:
            returns_tensor = (returns_tensor - returns_tensor.mean()) / (
                returns_tensor.std() + 1e-8
            )

        return returns_tensor

    def compute_policy_loss(
        self,
        log_probs: list[torch.Tensor],
        returns: torch.Tensor,
    ) -> torch.Tensor:
        """Compute policy gradient loss.

        Args:
            log_probs: Log probabilities of actions
            returns: Computed returns

        Returns:
            Policy loss
        """
        policy_loss = torch.tensor(0.0, device=self.device)

        for log_prob, ret in zip(log_probs, returns):
            # REINFORCE: -log_prob * return
            policy_loss = policy_loss - log_prob * ret

        return policy_loss / len(log_probs)

    def train_step(
        self,
        trajectory: Trajectory,
    ) -> dict[str, float]:
        """Execute a single training step.

        Args:
            trajectory: Trajectory to learn from

        Returns:
            Dictionary of metrics
        """
        self.router.train()

        # Compute returns
        returns = self.compute_returns(trajectory.rewards).to(self.device)

        # Compute policy loss
        policy_loss = self.compute_policy_loss(trajectory.log_probs, returns)

        # Compute entropy bonus (encourage exploration)
        entropy = torch.tensor(0.0, device=self.device)
        for state in trajectory.states:
            state = state.to(self.device)
            h_x_norm = F.normalize(state.unsqueeze(0), p=2, dim=-1)
            expert_norm = F.normalize(self.router.expert_embeddings, p=2, dim=-1)
            logits = torch.matmul(h_x_norm, expert_norm.T)
            probs = F.softmax(logits, dim=-1)
            entropy = entropy - (probs * torch.log(probs + 1e-10)).sum()

        entropy = entropy / len(trajectory.states)

        # Total loss
        loss = policy_loss - self.entropy_coef * entropy

        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.router.parameters(),
            self.config.gradient_clip,
        )
        self.optimizer.step()

        self.global_step += 1

        return {
            "loss": loss.item(),
            "policy_loss": policy_loss.item(),
            "entropy": entropy.item(),
            "mean_return": returns.mean().item(),
        }

    def collect_trajectory(
        self,
        env_step_fn: Callable[
            [torch.Tensor], tuple[torch.Tensor, float, bool, dict[str, Any]]
        ],
        initial_state: torch.Tensor,
        max_steps: int = 10,
    ) -> Trajectory:
        """Collect a trajectory by interacting with environment.

        This is a stub - in a full implementation, this would interact
        with the actual environment.

        Args:
            env_step_fn: Function that takes action and returns (next_state, reward, done, info)
            initial_state: Initial state embedding
            max_steps: Maximum steps to collect

        Returns:
            Collected trajectory
        """
        states: list[torch.Tensor] = []
        actions: list[int] = []
        rewards: list[float] = []
        log_probs: list[torch.Tensor] = []

        state = initial_state

        for _ in range(max_steps):
            # Sample action from router
            self.router.eval()
            with torch.no_grad():
                route_decision = self.router(state.unsqueeze(0))

            action = route_decision.top_expert_idx

            # Compute log prob
            h_x_norm = F.normalize(state.unsqueeze(0), p=2, dim=-1)
            expert_norm = F.normalize(self.router.expert_embeddings, p=2, dim=-1)
            logits = torch.matmul(h_x_norm, expert_norm.T)
            log_prob = F.log_softmax(logits, dim=-1)[0, action]

            # Step environment
            next_state, reward, done, info = env_step_fn(action)

            # Store
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            log_probs.append(log_prob)

            if done:
                break

            state = next_state

        return Trajectory(
            states=states,
            actions=actions,
            rewards=rewards,
            log_probs=log_probs,
        )

    def train(
        self,
        num_episodes: int,
        env_step_fn: Callable,
        get_initial_state_fn: Callable[[], torch.Tensor],
    ) -> dict[str, list[float]]:
        """Train for multiple episodes.

        Args:
            num_episodes: Number of episodes to train
            env_step_fn: Environment step function
            get_initial_state_fn: Function to get initial state

        Returns:
            Training history
        """
        history: dict[str, list[float]] = {
            "loss": [],
            "mean_return": [],
        }

        for episode in range(num_episodes):
            # Collect trajectory
            initial_state = get_initial_state_fn()
            trajectory = self.collect_trajectory(env_step_fn, initial_state)

            # Train
            metrics = self.train_step(trajectory)

            history["loss"].append(metrics["loss"])
            history["mean_return"].append(metrics["mean_return"])

            if (episode + 1) % 10 == 0:
                logger.info(
                    f"Episode {episode + 1}/{num_episodes}: "
                    f"loss={metrics['loss']:.4f}, "
                    f"return={metrics['mean_return']:.4f}"
                )

        return history


# =============================================================================
# PPO Stub (Interface Only)
# =============================================================================


class PPOTrainer:
    """PPO Trainer (Interface stub for V0).

    This is an interface stub only. Full implementation in future versions.
    """

    def __init__(
        self,
        router: NoisyTopKRouter,
        config: Optional[TrainConfig] = None,
        device: str = "cpu",
    ):
        """Initialize PPO trainer stub.

        Args:
            router: Router to train
            config: Training configuration
            device: Device to use
        """
        self.router = router
        self.config = config or TrainConfig()
        self.device = device

        logger.warning(
            "PPOTrainer is an interface stub in V0. "
            "Not implemented - use OfflineSupervisedTrainer."
        )

    def train(self, *args, **kwargs) -> None:
        """Train (not implemented).

        Raises:
            NotImplementedError: Always
        """
        raise NotImplementedError(
            "PPO training is not implemented in V0. "
            "Use OfflineSupervisedTrainer as the default training mode."
        )


# =============================================================================
# Factory Function
# =============================================================================


def create_reinforce_trainer(
    router: NoisyTopKRouter,
    config: Optional[TrainConfig] = None,
    device: str = "cpu",
) -> REINFORCETrainer:
    """Create a REINFORCE trainer.

    Args:
        router: Router to train
        config: Training configuration
        device: Device to use

    Returns:
        Trainer instance
    """
    return REINFORCETrainer(
        router=router,
        config=config,
        device=device,
    )
