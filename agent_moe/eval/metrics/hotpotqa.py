"""
HotpotQA evaluation metric for Agent-MoE.

HotpotQA is a multi-hop question answering dataset.
Uses F1 and EM (Exact Match) metrics.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any

from agent_moe.eval.metrics.base import BaseMetric, MetricResult, normalize_answer


class HotpotQAMetric(BaseMetric):
    """HotpotQA evaluation metric.

    Computes F1 score and Exact Match for QA evaluation.
    """

    @property
    def name(self) -> str:
        return "hotpotqa"

    def __init__(self, use_f1: bool = True):
        """Initialize the metric.

        Args:
            use_f1: Whether to use F1 as primary score (vs EM)
        """
        self.use_f1 = use_f1

    def _tokenize(self, text: str) -> list[str]:
        """Tokenize text for F1 computation.

        Args:
            text: Text to tokenize

        Returns:
            List of tokens
        """
        # Normalize
        text = normalize_answer(text)

        # Tokenize by whitespace
        tokens = text.split()

        return tokens

    def _compute_f1(
        self,
        prediction: str,
        ground_truth: str,
    ) -> tuple[float, float, float]:
        """Compute F1 score.

        Args:
            prediction: Predicted answer
            ground_truth: Ground truth answer

        Returns:
            Tuple of (f1, precision, recall)
        """
        pred_tokens = self._tokenize(prediction)
        gt_tokens = self._tokenize(ground_truth)

        # Handle empty cases
        if not pred_tokens and not gt_tokens:
            return 1.0, 1.0, 1.0
        if not pred_tokens or not gt_tokens:
            return 0.0, 0.0, 0.0

        # Count common tokens
        pred_counts = Counter(pred_tokens)
        gt_counts = Counter(gt_tokens)

        common = 0
        for token in pred_counts:
            common += min(pred_counts[token], gt_counts.get(token, 0))

        # Compute precision and recall
        precision = common / len(pred_tokens) if pred_tokens else 0.0
        recall = common / len(gt_tokens) if gt_tokens else 0.0

        # Compute F1
        if precision + recall == 0:
            f1 = 0.0
        else:
            f1 = 2 * precision * recall / (precision + recall)

        return f1, precision, recall

    def _compute_em(
        self,
        prediction: str,
        ground_truth: str,
    ) -> bool:
        """Compute Exact Match.

        Args:
            prediction: Predicted answer
            ground_truth: Ground truth answer

        Returns:
            Whether answers match exactly
        """
        pred_norm = normalize_answer(prediction)
        gt_norm = normalize_answer(ground_truth)

        return pred_norm == gt_norm

    def evaluate(
        self,
        prediction: str,
        ground_truth: str,
        **kwargs,
    ) -> MetricResult:
        """Evaluate HotpotQA prediction.

        Args:
            prediction: Model's prediction
            ground_truth: Ground truth answer

        Returns:
            MetricResult with F1/EM scores
        """
        # Compute metrics
        f1, precision, recall = self._compute_f1(prediction, ground_truth)
        em = self._compute_em(prediction, ground_truth)

        # Primary score
        if self.use_f1:
            score = f1
            correct = f1 >= 0.5  # Threshold for "correct"
        else:
            score = 1.0 if em else 0.0
            correct = em

        return MetricResult(
            score=score,
            correct=correct,
            details={
                "f1": f1,
                "precision": precision,
                "recall": recall,
                "exact_match": em,
                "prediction_normalized": normalize_answer(prediction)[:100],
                "ground_truth_normalized": normalize_answer(ground_truth)[:100],
            },
        )

    def aggregate(
        self,
        results: list[MetricResult],
    ) -> dict[str, float]:
        """Aggregate HotpotQA results.

        Args:
            results: List of results

        Returns:
            Aggregated metrics
        """
        if not results:
            return {
                "f1": 0.0,
                "em": 0.0,
                "accuracy": 0.0,
            }

        f1_scores = [r.details["f1"] for r in results]
        em_scores = [1.0 if r.details["exact_match"] else 0.0 for r in results]

        return {
            "f1": sum(f1_scores) / len(f1_scores),
            "em": sum(em_scores) / len(em_scores),
            "accuracy": sum(1 for r in results if r.correct) / len(results),
            "total": len(results),
        }


def create_hotpotqa_metric(use_f1: bool = True) -> HotpotQAMetric:
    """Create a HotpotQA metric.

    Args:
        use_f1: Whether to use F1 as primary score

    Returns:
        HotpotQAMetric instance
    """
    return HotpotQAMetric(use_f1=use_f1)
