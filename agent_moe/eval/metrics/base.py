"""
Base metric interface for Agent-MoE evaluation.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class MetricResult:
    """Result from a metric evaluation.

    Attributes:
        score: Primary score (0.0 to 1.0)
        correct: Whether the answer is correct
        details: Additional details
    """

    score: float
    correct: bool
    details: dict[str, Any]


class BaseMetric(ABC):
    """Abstract base class for evaluation metrics."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Name of the metric."""
        pass

    @abstractmethod
    def evaluate(
        self,
        prediction: str,
        ground_truth: str,
        **kwargs,
    ) -> MetricResult:
        """Evaluate a prediction against ground truth.

        Args:
            prediction: Model's prediction
            ground_truth: Ground truth answer
            **kwargs: Additional arguments

        Returns:
            MetricResult with score and details
        """
        pass

    def batch_evaluate(
        self,
        predictions: list[str],
        ground_truths: list[str],
    ) -> list[MetricResult]:
        """Evaluate a batch of predictions.

        Args:
            predictions: List of predictions
            ground_truths: List of ground truths

        Returns:
            List of MetricResults
        """
        return [
            self.evaluate(pred, gt)
            for pred, gt in zip(predictions, ground_truths)
        ]

    def aggregate(
        self,
        results: list[MetricResult],
    ) -> dict[str, float]:
        """Aggregate multiple results.

        Args:
            results: List of results to aggregate

        Returns:
            Aggregated metrics
        """
        if not results:
            return {"accuracy": 0.0, "mean_score": 0.0}

        correct_count = sum(1 for r in results if r.correct)
        mean_score = sum(r.score for r in results) / len(results)

        return {
            "accuracy": correct_count / len(results),
            "mean_score": mean_score,
            "total": len(results),
            "correct": correct_count,
        }


class ExactMatchMetric(BaseMetric):
    """Simple exact match metric."""

    @property
    def name(self) -> str:
        return "exact_match"

    def evaluate(
        self,
        prediction: str,
        ground_truth: str,
        **kwargs,
    ) -> MetricResult:
        """Check if prediction exactly matches ground truth.

        Args:
            prediction: Model's prediction
            ground_truth: Ground truth

        Returns:
            MetricResult
        """
        # Normalize
        pred_norm = prediction.strip().lower()
        gt_norm = ground_truth.strip().lower()

        correct = pred_norm == gt_norm
        score = 1.0 if correct else 0.0

        return MetricResult(
            score=score,
            correct=correct,
            details={
                "prediction_normalized": pred_norm[:100],
                "ground_truth_normalized": gt_norm[:100],
            },
        )


class ContainsAnswerMetric(BaseMetric):
    """Check if prediction contains the ground truth answer."""

    @property
    def name(self) -> str:
        return "contains_answer"

    def evaluate(
        self,
        prediction: str,
        ground_truth: str,
        **kwargs,
    ) -> MetricResult:
        """Check if prediction contains ground truth.

        Args:
            prediction: Model's prediction
            ground_truth: Ground truth

        Returns:
            MetricResult
        """
        pred_norm = prediction.strip().lower()
        gt_norm = ground_truth.strip().lower()

        correct = gt_norm in pred_norm
        score = 1.0 if correct else 0.0

        return MetricResult(
            score=score,
            correct=correct,
            details={
                "prediction_length": len(prediction),
                "ground_truth_length": len(ground_truth),
            },
        )


def normalize_answer(text: str) -> str:
    """Normalize answer text for comparison.

    Args:
        text: Text to normalize

    Returns:
        Normalized text
    """
    # Lowercase
    text = text.lower()

    # Remove articles
    text = re.sub(r"\b(a|an|the)\b", " ", text)

    # Remove punctuation
    text = re.sub(r"[^\w\s]", "", text)

    # Remove extra whitespace
    text = " ".join(text.split())

    return text.strip()


def extract_number(text: str) -> Optional[float]:
    """Extract a number from text.

    Args:
        text: Text to extract from

    Returns:
        Extracted number or None
    """
    # Remove commas from numbers
    text = text.replace(",", "")

    # Find all numbers (including decimals and negatives)
    numbers = re.findall(r"-?\d+\.?\d*", text)

    if numbers:
        try:
            return float(numbers[-1])  # Return last number (often the final answer)
        except ValueError:
            pass

    return None
