"""
Evaluation Runner for Agent-MoE.

End-to-end evaluation on benchmarks with async inference,
caching, and detailed logging.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from agent_moe.core.engine import AgentEngine, EngineResult
from agent_moe.core.types import EngineConfig, EvalConfig, EvalSample, ExpertType
from agent_moe.eval.metrics.base import BaseMetric, MetricResult
from agent_moe.eval.metrics.gsm8k import GSM8KMetric
from agent_moe.eval.metrics.hotpotqa import HotpotQAMetric

logger = logging.getLogger(__name__)


# =============================================================================
# Result Types
# =============================================================================


@dataclass
class EvalResult:
    """Overall evaluation result.

    Attributes:
        dataset: Dataset name
        num_samples: Number of samples evaluated
        accuracy: Overall accuracy
        metrics: Detailed metric results
        samples: Individual sample results
        total_cost: Total estimated cost
        total_time_ms: Total evaluation time
        expert_usage: Expert usage statistics
    """

    dataset: str
    num_samples: int
    accuracy: float
    metrics: dict[str, float]
    samples: list[EvalSample]
    total_cost: float = 0.0
    total_time_ms: float = 0.0
    expert_usage: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "dataset": self.dataset,
            "num_samples": self.num_samples,
            "accuracy": self.accuracy,
            "metrics": self.metrics,
            "total_cost": self.total_cost,
            "total_time_ms": self.total_time_ms,
            "expert_usage": self.expert_usage,
        }

    def save(self, path: Path) -> None:
        """Save results to file.

        Args:
            path: Path to save to
        """
        path.parent.mkdir(parents=True, exist_ok=True)

        # Save summary
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

        # Save detailed samples
        samples_path = path.with_suffix(".samples.json")
        samples_data = [
            {
                "sample_id": s.sample_id,
                "query": s.query,
                "ground_truth": s.ground_truth,
                "predicted_answer": s.predicted_answer,
                "chosen_experts": [e.value for e in s.chosen_experts],
                "metric_score": s.metric_score,
                "total_cost": s.total_cost,
            }
            for s in self.samples
        ]
        with open(samples_path, "w") as f:
            json.dump(samples_data, f, indent=2)

        logger.info(f"Saved evaluation results to {path}")


# =============================================================================
# Dataset Loading
# =============================================================================


def load_gsm8k(
    split: str = "test",
    num_samples: Optional[int] = None,
    seed: int = 42,
) -> list[tuple[str, str]]:
    """Load GSM8K dataset.

    Args:
        split: Dataset split (train, test)
        num_samples: Number of samples to load (None = all)
        seed: Random seed for sampling

    Returns:
        List of (question, answer) tuples
    """
    try:
        from datasets import load_dataset

        dataset = load_dataset("gsm8k", "main", split=split)

        samples = [(item["question"], item["answer"]) for item in dataset]

        if num_samples and num_samples < len(samples):
            random.seed(seed)
            samples = random.sample(samples, num_samples)

        return samples

    except ImportError:
        logger.warning("datasets library not installed. Using mock data.")
        return [
            (
                "Janet's ducks lay 16 eggs per day. She eats 3 for breakfast. How many does she have left?",
                "#### 13",
            ),
            (
                "A store has 5 shelves with 8 books each. How many books total?",
                "#### 40",
            ),
        ]


def load_hotpotqa(
    split: str = "validation",
    num_samples: Optional[int] = None,
    seed: int = 42,
) -> list[tuple[str, str]]:
    """Load HotpotQA dataset.

    Args:
        split: Dataset split
        num_samples: Number of samples
        seed: Random seed

    Returns:
        List of (question, answer) tuples
    """
    try:
        from datasets import load_dataset

        dataset = load_dataset("hotpot_qa", "fullwiki", split=split)

        samples = [(item["question"], item["answer"]) for item in dataset]

        if num_samples and num_samples < len(samples):
            random.seed(seed)
            samples = random.sample(samples, num_samples)

        return samples

    except ImportError:
        logger.warning("datasets library not installed. Using mock data.")
        return [
            (
                "What is the capital of France?",
                "Paris",
            ),
            (
                "Who wrote Romeo and Juliet?",
                "William Shakespeare",
            ),
        ]


# =============================================================================
# Evaluation Runner
# =============================================================================


class EvalRunner:
    """Evaluation runner for Agent-MoE.

    Supports:
    - Multiple benchmarks (GSM8K, HotpotQA)
    - Async inference with concurrency control
    - Result caching
    - Detailed per-sample logging
    """

    DATASET_LOADERS = {
        "gsm8k": load_gsm8k,
        "hotpotqa": load_hotpotqa,
    }

    METRICS = {
        "gsm8k": GSM8KMetric,
        "hotpotqa": HotpotQAMetric,
    }

    def __init__(
        self,
        engine: AgentEngine,
        config: Optional[EvalConfig] = None,
    ):
        """Initialize the runner.

        Args:
            engine: Agent engine to evaluate
            config: Evaluation configuration
        """
        self.engine = engine
        self.config = config or EvalConfig()

        # Result cache
        self._cache: dict[str, EngineResult] = {}

    def _get_metric(self, dataset: str) -> BaseMetric:
        """Get metric for dataset.

        Args:
            dataset: Dataset name

        Returns:
            Metric instance
        """
        metric_cls = self.METRICS.get(dataset)
        if metric_cls is None:
            raise ValueError(f"Unknown dataset: {dataset}")
        return metric_cls()

    def _load_dataset(
        self,
        dataset: str,
        split: str,
        num_samples: Optional[int],
    ) -> list[tuple[str, str]]:
        """Load dataset.

        Args:
            dataset: Dataset name
            split: Dataset split
            num_samples: Number of samples

        Returns:
            List of (question, answer) tuples
        """
        loader = self.DATASET_LOADERS.get(dataset)
        if loader is None:
            raise ValueError(f"Unknown dataset: {dataset}")

        return loader(split=split, num_samples=num_samples, seed=self.config.seed)

    def evaluate_sample(
        self,
        query: str,
        ground_truth: str,
        metric: BaseMetric,
        sample_id: str,
    ) -> EvalSample:
        """Evaluate a single sample.

        Args:
            query: Query/question
            ground_truth: Ground truth answer
            metric: Metric to use
            sample_id: Sample identifier

        Returns:
            EvalSample with results
        """
        # Check cache
        cache_key = f"{query}:{ground_truth}"
        if self.config.cache_results and cache_key in self._cache:
            result = self._cache[cache_key]
        else:
            # Run engine
            result = self.engine.run(query, task_id=sample_id)

            # Cache
            if self.config.cache_results:
                self._cache[cache_key] = result

        # Evaluate
        metric_result = metric.evaluate(result.final_answer, ground_truth)

        # Build sample result
        chosen_experts = [step.expert_type for step in result.trajectory]

        return EvalSample(
            sample_id=sample_id,
            query=query,
            ground_truth=ground_truth,
            predicted_answer=result.final_answer,
            chosen_experts=chosen_experts,
            route_probs=[
                step.route_decision.top_expert_prob
                for step in result.trajectory
            ],
            memory_stats={
                "final_l1_items": len(result.trajectory[-1].memory_view.items)
                if result.trajectory
                else 0,
            },
            total_cost=result.total_cost,
            metric_score=metric_result.score,
            trajectory=result.trajectory,
        )

    def run(
        self,
        dataset: Optional[str] = None,
        split: Optional[str] = None,
        num_samples: Optional[int] = None,
    ) -> EvalResult:
        """Run evaluation on a dataset.

        Args:
            dataset: Dataset name (uses config default if None)
            split: Dataset split
            num_samples: Number of samples

        Returns:
            EvalResult with overall and per-sample results
        """
        dataset = dataset or self.config.dataset_name
        split = split or self.config.split
        num_samples = num_samples or self.config.num_samples

        logger.info(f"Starting evaluation on {dataset} ({split})")
        start_time = time.time()

        # Set seed for reproducibility
        if self.config.deterministic:
            random.seed(self.config.seed)

        # Load dataset
        samples = self._load_dataset(dataset, split, num_samples)
        logger.info(f"Loaded {len(samples)} samples")

        # Get metric
        metric = self._get_metric(dataset)

        # Evaluate each sample
        eval_samples: list[EvalSample] = []
        metric_results: list[MetricResult] = []
        expert_usage: dict[str, int] = {}
        total_cost = 0.0

        for i, (query, ground_truth) in enumerate(samples):
            sample_id = f"{dataset}_{i:05d}"

            try:
                sample = self.evaluate_sample(
                    query=query,
                    ground_truth=ground_truth,
                    metric=metric,
                    sample_id=sample_id,
                )
                eval_samples.append(sample)

                # Track metrics
                metric_results.append(
                    MetricResult(
                        score=sample.metric_score,
                        correct=sample.metric_score >= 0.5,
                        details={},
                    )
                )

                # Track expert usage
                for expert_type in sample.chosen_experts:
                    expert_name = expert_type.value
                    expert_usage[expert_name] = expert_usage.get(expert_name, 0) + 1

                # Track cost
                total_cost += sample.total_cost

                if (i + 1) % 10 == 0:
                    logger.info(
                        f"Evaluated {i + 1}/{len(samples)} samples, "
                        f"accuracy so far: {sum(1 for r in metric_results if r.correct) / len(metric_results):.2%}"
                    )

            except Exception as e:
                logger.error(f"Error evaluating sample {sample_id}: {e}")
                # Add failed sample
                eval_samples.append(
                    EvalSample(
                        sample_id=sample_id,
                        query=query,
                        ground_truth=ground_truth,
                        predicted_answer="",
                        metric_score=0.0,
                    )
                )
                metric_results.append(
                    MetricResult(score=0.0, correct=False, details={"error": str(e)})
                )

        # Aggregate results
        aggregated = metric.aggregate(metric_results)
        total_time = (time.time() - start_time) * 1000

        result = EvalResult(
            dataset=dataset,
            num_samples=len(samples),
            accuracy=aggregated["accuracy"],
            metrics=aggregated,
            samples=eval_samples,
            total_cost=total_cost,
            total_time_ms=total_time,
            expert_usage=expert_usage,
        )

        logger.info(
            f"Evaluation complete: accuracy={result.accuracy:.2%}, "
            f"total_cost=${total_cost:.4f}, "
            f"time={total_time / 1000:.1f}s"
        )

        return result

    async def run_async(
        self,
        dataset: Optional[str] = None,
        split: Optional[str] = None,
        num_samples: Optional[int] = None,
    ) -> EvalResult:
        """Run evaluation asynchronously with concurrency control.

        Args:
            dataset: Dataset name
            split: Dataset split
            num_samples: Number of samples

        Returns:
            EvalResult
        """
        # For V0, just wrap sync implementation
        # Full async implementation in future versions
        return self.run(dataset, split, num_samples)

    def clear_cache(self) -> None:
        """Clear result cache."""
        self._cache.clear()


# =============================================================================
# Factory Function
# =============================================================================


def create_eval_runner(
    engine: AgentEngine,
    config: Optional[EvalConfig] = None,
) -> EvalRunner:
    """Create an evaluation runner.

    Args:
        engine: Agent engine
        config: Evaluation configuration

    Returns:
        EvalRunner instance
    """
    return EvalRunner(engine=engine, config=config)
