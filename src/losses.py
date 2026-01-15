"""
Loss functions for Braille segmentation.

Combines BCEWithLogitsLoss and Dice loss to handle class imbalance.
Braille dots typically occupy a small fraction of the image, making
pure BCE loss prone to predicting all-background. Dice loss directly
optimizes the overlap metric and is less sensitive to class imbalance.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Dice loss for binary segmentation.

    Dice = 2 * |A ∩ B| / (|A| + |B|)
    Loss = 1 - Dice

    Works on logits (applies sigmoid internally) or probabilities.
    """

    def __init__(self, smooth: float = 1.0, apply_sigmoid: bool = True):
        """
        Args:
            smooth: Smoothing factor to avoid division by zero
            apply_sigmoid: If True, apply sigmoid to inputs (for logits input)
        """
        super().__init__()
        self.smooth = smooth
        self.apply_sigmoid = apply_sigmoid

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute Dice loss.

        Args:
            logits: Model output (B, 1, H, W), logits if apply_sigmoid=True
            targets: Ground truth masks (B, 1, H, W), values in {0, 1}

        Returns:
            Scalar Dice loss
        """
        if self.apply_sigmoid:
            probs = torch.sigmoid(logits)
        else:
            probs = logits

        # Flatten spatial dimensions
        probs = probs.view(-1)
        targets = targets.view(-1)

        # Compute Dice coefficient
        intersection = (probs * targets).sum()
        dice = (2.0 * intersection + self.smooth) / (
            probs.sum() + targets.sum() + self.smooth
        )

        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """
    Combined BCE and Dice loss.

    This combination works well for binary segmentation with class imbalance:
    - BCE provides pixel-wise supervision signal
    - Dice optimizes region overlap directly

    The weights can be adjusted based on dataset characteristics.
    """

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1.0,
        pos_weight: float = None,
    ):
        """
        Args:
            bce_weight: Weight for BCE loss component
            dice_weight: Weight for Dice loss component
            smooth: Smoothing factor for Dice loss
            pos_weight: Positive class weight for BCE (for additional imbalance handling)
        """
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

        # BCE with logits for numerical stability
        if pos_weight is not None:
            self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))
        else:
            self.bce = nn.BCEWithLogitsLoss()

        self.dice = DiceLoss(smooth=smooth, apply_sigmoid=True)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute combined loss.

        Args:
            logits: Model output (B, 1, H, W)
            targets: Ground truth masks (B, 1, H, W)

        Returns:
            Combined loss value
        """
        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)

        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


class FocalDiceLoss(nn.Module):
    """
    Alternative: Focal + Dice loss.

    Focal loss down-weights easy examples, focusing learning on hard cases.
    Can be useful if standard BCE+Dice struggles with difficult patches.
    """

    def __init__(
        self,
        focal_weight: float = 0.5,
        dice_weight: float = 0.5,
        gamma: float = 2.0,
        alpha: float = 0.25,
        smooth: float = 1.0,
    ):
        super().__init__()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.gamma = gamma
        self.alpha = alpha
        self.dice = DiceLoss(smooth=smooth, apply_sigmoid=True)

    def focal_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss from logits."""
        probs = torch.sigmoid(logits)
        ce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")

        # Focal weight
        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma

        # Alpha weighting
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        focal_loss = alpha_t * focal_weight * ce_loss
        return focal_loss.mean()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        focal = self.focal_loss(logits, targets)
        dice = self.dice(logits, targets)
        return self.focal_weight * focal + self.dice_weight * dice
