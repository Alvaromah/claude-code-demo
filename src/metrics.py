"""
Evaluation metrics for binary segmentation.

All metrics are computed on thresholded predictions (after sigmoid + threshold).
Supports both batch-wise and accumulating (epoch-wise) computation.
"""

from typing import Dict, Optional

import torch
import numpy as np


def compute_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-6,
) -> Dict[str, float]:
    """
    Compute segmentation metrics for a batch.

    Args:
        preds: Model predictions (B, 1, H, W), logits or probabilities
        targets: Ground truth masks (B, 1, H, W), binary {0, 1}
        threshold: Threshold for binarizing predictions
        smooth: Smoothing factor to avoid division by zero

    Returns:
        Dictionary with dice, iou, precision, recall
    """
    # Apply sigmoid if predictions are logits (check range)
    if preds.min() < 0 or preds.max() > 1:
        preds = torch.sigmoid(preds)

    # Threshold predictions
    preds_binary = (preds > threshold).float()

    # Flatten for computation
    preds_flat = preds_binary.view(-1)
    targets_flat = targets.view(-1)

    # True positives, false positives, false negatives
    tp = (preds_flat * targets_flat).sum()
    fp = (preds_flat * (1 - targets_flat)).sum()
    fn = ((1 - preds_flat) * targets_flat).sum()

    # Dice / F1 score
    dice = (2 * tp + smooth) / (2 * tp + fp + fn + smooth)

    # IoU / Jaccard index
    iou = (tp + smooth) / (tp + fp + fn + smooth)

    # Precision
    precision = (tp + smooth) / (tp + fp + smooth)

    # Recall / Sensitivity
    recall = (tp + smooth) / (tp + fn + smooth)

    return {
        "dice": dice.item(),
        "iou": iou.item(),
        "precision": precision.item(),
        "recall": recall.item(),
    }


class MetricAccumulator:
    """
    Accumulates metrics over multiple batches for epoch-level computation.

    Uses running sums of TP, FP, FN to compute accurate epoch metrics
    (rather than averaging per-batch metrics which can be biased).
    """

    def __init__(self, threshold: float = 0.5, smooth: float = 1e-6):
        self.threshold = threshold
        self.smooth = smooth
        self.reset()

    def reset(self) -> None:
        """Reset accumulated values."""
        self.tp = 0.0
        self.fp = 0.0
        self.fn = 0.0
        self.total_loss = 0.0
        self.num_batches = 0

    def update(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        loss: Optional[float] = None,
    ) -> None:
        """
        Update accumulator with a batch.

        Args:
            preds: Model predictions (B, 1, H, W)
            targets: Ground truth masks (B, 1, H, W)
            loss: Optional loss value for this batch
        """
        with torch.no_grad():
            # Apply sigmoid if needed
            if preds.min() < 0 or preds.max() > 1:
                preds = torch.sigmoid(preds)

            # Threshold predictions
            preds_binary = (preds > self.threshold).float()

            # Flatten
            preds_flat = preds_binary.view(-1)
            targets_flat = targets.view(-1)

            # Accumulate
            self.tp += (preds_flat * targets_flat).sum().item()
            self.fp += (preds_flat * (1 - targets_flat)).sum().item()
            self.fn += ((1 - preds_flat) * targets_flat).sum().item()

            if loss is not None:
                self.total_loss += loss
            self.num_batches += 1

    def compute(self) -> Dict[str, float]:
        """
        Compute final metrics from accumulated values.

        Returns:
            Dictionary with dice, iou, precision, recall, and optionally loss
        """
        dice = (2 * self.tp + self.smooth) / (
            2 * self.tp + self.fp + self.fn + self.smooth
        )
        iou = (self.tp + self.smooth) / (self.tp + self.fp + self.fn + self.smooth)
        precision = (self.tp + self.smooth) / (self.tp + self.fp + self.smooth)
        recall = (self.tp + self.smooth) / (self.tp + self.fn + self.smooth)

        metrics = {
            "dice": dice,
            "iou": iou,
            "precision": precision,
            "recall": recall,
        }

        if self.num_batches > 0:
            metrics["loss"] = self.total_loss / self.num_batches

        return metrics


def format_metrics(metrics: Dict[str, float], prefix: str = "") -> str:
    """Format metrics dictionary as a readable string."""
    parts = []
    for key, value in metrics.items():
        if prefix:
            parts.append(f"{prefix}/{key}: {value:.4f}")
        else:
            parts.append(f"{key}: {value:.4f}")
    return " | ".join(parts)
