"""
Offline Counterfactual Supervised Training for Agent-MoE.

Default training mode: For each state, run all experts offline to estimate
metric-based correctness + cost proxy, then train router via weighted cross-entropy.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from agent_moe.core.embedder import StateEmbedder
from agent_moe.core.engine import TrainingEngine
from agent_moe.core.router import NoisyTopKRouter
from agent_moe.core.types import (
    AgentState,
    EngineConfig,
    ExpertType,
    TrainConfig,
    TrainingSample,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Training Dataset
# =============================================================================


@dataclass
class SupervisedSample:
    """A single training sample.

    Attributes:
        state_embedding: Pre-computed embedding vector
        target_expert: Target expert index (hard label)
        soft_targets: Soft target distribution
        sample_weight: Optional sample weight
        metadata: Additional metadata
    """

    state_embedding: torch.Tensor
    target_expert: int
    soft_targets: Optional[torch.Tensor] = None
    sample_weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


class RouterTrainingDataset(Dataset):
    """Dataset for router training."""

    def __init__(
        self,
        samples: list[SupervisedSample],
    ):
        """Initialize the dataset.

        Args:
            samples: List of training samples
        """
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.samples[idx]

        item = {
            "embedding": sample.state_embedding,
            "target": torch.tensor(sample.target_expert, dtype=torch.long),
            "weight": torch.tensor(sample.sample_weight, dtype=torch.float32),
        }

        if sample.soft_targets is not None:
            item["soft_targets"] = sample.soft_targets

        return item


# =============================================================================
# Training Loop
# =============================================================================


class OfflineSupervisedTrainer:
    """Trainer for offline counterfactual supervised learning.

    For each state:
    1. Run all experts to get outputs
    2. Compute correctness using task metric
    3. Compute reward = correctness - lambda * cost - mu * verbosity
    4. Choose best expert(s) based on reward
    5. Train router via cross-entropy to predict best expert
    """

    def __init__(
        self,
        router: NoisyTopKRouter,
        config: Optional[TrainConfig] = None,
        device: str = "cpu",
    ):
        """Initialize the trainer.

        Args:
            router: Router to train
            config: Training configuration
            device: Device to train on
        """
        self.router = router.to(device)
        self.config = config or TrainConfig()
        self.device = device

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.router.parameters(),
            lr=self.config.learning_rate,
        )

        # Loss function
        self.criterion = nn.CrossEntropyLoss(reduction="none")

        # Training state
        self.global_step = 0
        self.best_loss = float("inf")

    def _compute_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        soft_targets: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute training loss.

        Args:
            logits: Router logits (batch, num_experts)
            targets: Target expert indices (batch,)
            soft_targets: Optional soft targets (batch, num_experts)
            weights: Optional sample weights (batch,)

        Returns:
            Scalar loss
        """
        if self.config.soft_labels and soft_targets is not None:
            # KL divergence for soft labels
            log_probs = F.log_softmax(logits, dim=-1)
            loss = F.kl_div(
                log_probs,
                soft_targets,
                reduction="none",
            ).sum(dim=-1)
        else:
            # Cross-entropy for hard labels
            loss = self.criterion(logits, targets)

        # Apply sample weights
        if weights is not None:
            loss = loss * weights

        return loss.mean()

    def train_step(
        self,
        batch: dict[str, torch.Tensor],
    ) -> dict[str, float]:
        """Execute a single training step.

        Args:
            batch: Batch of training data

        Returns:
            Dictionary of metrics
        """
        self.router.train()

        # Move to device
        embeddings = batch["embedding"].to(self.device)
        targets = batch["target"].to(self.device)
        weights = batch.get("weight")
        soft_targets = batch.get("soft_targets")

        if weights is not None:
            weights = weights.to(self.device)
        if soft_targets is not None:
            soft_targets = soft_targets.to(self.device)

        # Forward pass
        _, _, probs, aux_loss = self.router.route_batch(embeddings)

        # Compute logits for loss
        # Reconstruct logits from router internals
        h_x_norm = F.normalize(embeddings, p=2, dim=-1)
        expert_norm = F.normalize(self.router.expert_embeddings, p=2, dim=-1)
        logits = torch.matmul(h_x_norm, expert_norm.T)

        # Compute main loss
        main_loss = self._compute_loss(logits, targets, soft_targets, weights)

        # Total loss
        total_loss = main_loss
        if aux_loss is not None:
            total_loss = total_loss + aux_loss

        # Backward pass
        self.optimizer.zero_grad()
        total_loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            self.router.parameters(),
            self.config.gradient_clip,
        )

        self.optimizer.step()
        self.global_step += 1

        # Compute accuracy
        preds = logits.argmax(dim=-1)
        accuracy = (preds == targets).float().mean().item()

        return {
            "loss": total_loss.item(),
            "main_loss": main_loss.item(),
            "aux_loss": aux_loss.item() if aux_loss is not None else 0.0,
            "accuracy": accuracy,
        }

    def train_epoch(
        self,
        dataloader: DataLoader,
    ) -> dict[str, float]:
        """Train for one epoch.

        Args:
            dataloader: Training data loader

        Returns:
            Dictionary of averaged metrics
        """
        total_metrics: dict[str, float] = {}
        num_batches = 0

        for batch in dataloader:
            metrics = self.train_step(batch)

            for k, v in metrics.items():
                total_metrics[k] = total_metrics.get(k, 0.0) + v
            num_batches += 1

        # Average
        return {k: v / num_batches for k, v in total_metrics.items()}

    def train(
        self,
        train_samples: list[SupervisedSample],
        val_samples: Optional[list[SupervisedSample]] = None,
        save_dir: Optional[str] = None,
    ) -> dict[str, list[float]]:
        """Full training loop.

        Args:
            train_samples: Training samples
            val_samples: Optional validation samples
            save_dir: Directory to save checkpoints

        Returns:
            Training history
        """
        # Set seed
        torch.manual_seed(self.config.seed)
        random.seed(self.config.seed)

        # Create dataloaders
        train_dataset = RouterTrainingDataset(train_samples)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
        )

        val_loader = None
        if val_samples:
            val_dataset = RouterTrainingDataset(val_samples)
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.config.batch_size,
            )

        history: dict[str, list[float]] = {
            "train_loss": [],
            "train_accuracy": [],
            "val_loss": [],
            "val_accuracy": [],
        }

        for epoch in range(self.config.num_epochs):
            # Train
            train_metrics = self.train_epoch(train_loader)
            history["train_loss"].append(train_metrics["loss"])
            history["train_accuracy"].append(train_metrics["accuracy"])

            # Validate
            if val_loader:
                val_metrics = self.evaluate(val_loader)
                history["val_loss"].append(val_metrics["loss"])
                history["val_accuracy"].append(val_metrics["accuracy"])

                # Save best
                if val_metrics["loss"] < self.best_loss and save_dir:
                    self.best_loss = val_metrics["loss"]
                    self.save_checkpoint(Path(save_dir) / "best_router.pt")

            logger.info(
                f"Epoch {epoch + 1}/{self.config.num_epochs}: "
                f"train_loss={train_metrics['loss']:.4f}, "
                f"train_acc={train_metrics['accuracy']:.4f}"
                + (
                    f", val_loss={history['val_loss'][-1]:.4f}, "
                    f"val_acc={history['val_accuracy'][-1]:.4f}"
                    if val_loader
                    else ""
                )
            )

        return history

    def evaluate(
        self,
        dataloader: DataLoader,
    ) -> dict[str, float]:
        """Evaluate on a dataset.

        Args:
            dataloader: Data loader

        Returns:
            Dictionary of metrics
        """
        self.router.eval()

        total_loss = 0.0
        total_accuracy = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in dataloader:
                embeddings = batch["embedding"].to(self.device)
                targets = batch["target"].to(self.device)
                soft_targets = batch.get("soft_targets")
                if soft_targets is not None:
                    soft_targets = soft_targets.to(self.device)

                # Forward
                h_x_norm = F.normalize(embeddings, p=2, dim=-1)
                expert_norm = F.normalize(self.router.expert_embeddings, p=2, dim=-1)
                logits = torch.matmul(h_x_norm, expert_norm.T)

                # Loss
                loss = self._compute_loss(logits, targets, soft_targets)
                total_loss += loss.item()

                # Accuracy
                preds = logits.argmax(dim=-1)
                accuracy = (preds == targets).float().mean().item()
                total_accuracy += accuracy

                num_batches += 1

        return {
            "loss": total_loss / num_batches,
            "accuracy": total_accuracy / num_batches,
        }

    def save_checkpoint(self, path: Path) -> None:
        """Save router checkpoint.

        Args:
            path: Path to save to
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "router_state_dict": self.router.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "global_step": self.global_step,
                "best_loss": self.best_loss,
                "config": self.config,
            },
            path,
        )
        logger.info(f"Saved checkpoint to {path}")

    def load_checkpoint(self, path: Path) -> None:
        """Load router checkpoint.

        Args:
            path: Path to load from
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.router.load_state_dict(checkpoint["router_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.global_step = checkpoint["global_step"]
        self.best_loss = checkpoint["best_loss"]
        logger.info(f"Loaded checkpoint from {path}")


# =============================================================================
# Data Collection
# =============================================================================


class OfflineDataCollector:
    """Collects training data by running all experts offline."""

    def __init__(
        self,
        engine: TrainingEngine,
        embedder: StateEmbedder,
    ):
        """Initialize the collector.

        Args:
            engine: Training engine
            embedder: State embedder
        """
        self.engine = engine
        self.embedder = embedder

    def collect_samples(
        self,
        queries: list[str],
        ground_truths: list[str],
        metric_fn: Callable[[str, str], float],
        save_path: Optional[Path] = None,
    ) -> list[SupervisedSample]:
        """Collect training samples from queries.

        Args:
            queries: List of queries
            ground_truths: List of ground truth answers
            metric_fn: Function to compute correctness
            save_path: Optional path to save samples

        Returns:
            List of training samples
        """
        samples: list[SupervisedSample] = []
        raw_samples: list[dict[str, Any]] = []

        for i, (query, gt) in enumerate(zip(queries, ground_truths)):
            logger.info(f"Collecting sample {i + 1}/{len(queries)}")

            # Collect training data
            raw = self.engine.collect_training_sample(query, gt, metric_fn)
            raw_samples.append(raw)

            # Convert to SupervisedSample
            sample = SupervisedSample(
                state_embedding=torch.tensor(raw["state_embedding"], dtype=torch.float32),
                target_expert=raw["target_expert"],
                soft_targets=torch.tensor(raw["soft_targets"], dtype=torch.float32),
                metadata={
                    "query": query,
                    "rewards": raw["rewards"],
                },
            )
            samples.append(sample)

        # Save raw samples
        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w") as f:
                json.dump(raw_samples, f, indent=2)
            logger.info(f"Saved {len(samples)} samples to {save_path}")

        return samples


# =============================================================================
# Factory Function
# =============================================================================


def create_supervised_trainer(
    router: NoisyTopKRouter,
    config: Optional[TrainConfig] = None,
    device: str = "cpu",
) -> OfflineSupervisedTrainer:
    """Create an offline supervised trainer.

    Args:
        router: Router to train
        config: Training configuration
        device: Device to use

    Returns:
        Trainer instance
    """
    return OfflineSupervisedTrainer(
        router=router,
        config=config,
        device=device,
    )
