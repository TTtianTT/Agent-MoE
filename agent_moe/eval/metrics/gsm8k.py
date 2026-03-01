"""
GSM8K evaluation metric for Agent-MoE.

GSM8K is a dataset of grade school math word problems.
The metric extracts numerical answers and compares them.
"""

from __future__ import annotations

import re
from typing import Optional

from agent_moe.eval.metrics.base import BaseMetric, MetricResult, extract_number


class GSM8KMetric(BaseMetric):
    """GSM8K evaluation metric.

    Extracts numerical answers and compares them with tolerance.
    """

    @property
    def name(self) -> str:
        return "gsm8k"

    def __init__(self, tolerance: float = 1e-5):
        """Initialize the metric.

        Args:
            tolerance: Numerical tolerance for comparison
        """
        self.tolerance = tolerance

    def _extract_gsm8k_answer(self, text: str) -> Optional[float]:
        """Extract answer in GSM8K format.

        GSM8K answers often have format: #### <number>

        Args:
            text: Text to extract from

        Returns:
            Extracted number or None
        """
        # Look for #### pattern (GSM8K format)
        match = re.search(r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)", text)
        if match:
            num_str = match.group(1).replace(",", "")
            try:
                return float(num_str)
            except ValueError:
                pass

        # Look for "answer is X" patterns
        patterns = [
            r"(?:the )?answer is[:\s]+(-?\d+(?:,\d{3})*(?:\.\d+)?)",
            r"(?:the )?final answer[:\s]+(-?\d+(?:,\d{3})*(?:\.\d+)?)",
            r"=\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*$",
            r"(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*$",  # Last number in text
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                num_str = match.group(1).replace(",", "")
                try:
                    return float(num_str)
                except ValueError:
                    continue

        # Fall back to generic number extraction
        return extract_number(text)

    def evaluate(
        self,
        prediction: str,
        ground_truth: str,
        **kwargs,
    ) -> MetricResult:
        """Evaluate GSM8K prediction.

        Args:
            prediction: Model's prediction
            ground_truth: Ground truth answer

        Returns:
            MetricResult with score
        """
        # Extract numbers
        pred_num = self._extract_gsm8k_answer(prediction)
        gt_num = self._extract_gsm8k_answer(ground_truth)

        # If ground truth is not a number, try direct extraction
        if gt_num is None:
            gt_num = extract_number(ground_truth)

        # Compare
        correct = False
        score = 0.0

        if pred_num is not None and gt_num is not None:
            # Compare with tolerance
            if abs(gt_num) < self.tolerance:
                correct = abs(pred_num - gt_num) < self.tolerance
            else:
                relative_error = abs(pred_num - gt_num) / abs(gt_num)
                correct = relative_error < self.tolerance

            if correct:
                score = 1.0

        return MetricResult(
            score=score,
            correct=correct,
            details={
                "predicted_number": pred_num,
                "ground_truth_number": gt_num,
                "prediction_raw": prediction[:200],
                "ground_truth_raw": ground_truth[:200],
            },
        )


def create_gsm8k_metric(tolerance: float = 1e-5) -> GSM8KMetric:
    """Create a GSM8K metric.

    Args:
        tolerance: Numerical tolerance

    Returns:
        GSM8KMetric instance
    """
    return GSM8KMetric(tolerance=tolerance)
