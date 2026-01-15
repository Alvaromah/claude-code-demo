"""
Model factory for Braille segmentation using segmentation_models_pytorch (SMP).

Architecture choice:
- U-Net: Classic encoder-decoder with skip connections. Good baseline.
- UnetPlusPlus: Dense skip connections may help with fine details like braille dots.
  We use standard Unet by default as it's faster and often sufficient.

Grayscale handling:
- SMP supports in_channels parameter for custom input channels.
- Using in_channels=1 allows true single-channel processing, which is more efficient
  than replicating to 3 channels. Most ImageNet-pretrained encoders can adapt to
  single-channel input with slight accuracy adjustment in the first conv layer.
- If an encoder doesn't support in_channels=1 well, set replicate_channels=True
  in the dataset and use in_channels=3.
"""

from typing import Optional

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


def create_model(
    encoder_name: str = "resnet50",
    encoder_weights: str = "imagenet",
    in_channels: int = 1,
    classes: int = 1,
    architecture: str = "unet",
) -> nn.Module:
    """
    Create a segmentation model using SMP.

    Args:
        encoder_name: Name of encoder backbone (e.g., "resnet34", "resnet50",
                      "efficientnet-b0", "timm-efficientnet-b3", etc.)
        encoder_weights: Pretrained weights ("imagenet" or None)
        in_channels: Number of input channels (1 for grayscale, 3 for RGB)
        classes: Number of output classes (1 for binary segmentation)
        architecture: Model architecture ("unet" or "unetplusplus")

    Returns:
        SMP model instance

    Note on grayscale input:
        Using in_channels=1 is preferred for efficiency. SMP handles this by
        adjusting the first convolutional layer of the encoder. The pretrained
        weights are adapted (usually by averaging RGB channels or similar).
        This works well for most encoders. If you observe poor convergence,
        try setting in_channels=3 and replicate_channels=True in the dataset.
    """
    # Common encoder arguments
    encoder_kwargs = {
        "encoder_name": encoder_name,
        "encoder_weights": encoder_weights,
        "in_channels": in_channels,
        "classes": classes,
    }

    if architecture.lower() == "unet":
        model = smp.Unet(**encoder_kwargs)
    elif architecture.lower() == "unetplusplus":
        # UnetPlusPlus has denser skip connections which may help preserve
        # fine dot details, but is slower to train and infer.
        model = smp.UnetPlusPlus(**encoder_kwargs)
    else:
        raise ValueError(f"Unknown architecture: {architecture}. Use 'unet' or 'unetplusplus'.")

    return model


def get_model_info(model: nn.Module) -> dict:
    """Get model information for logging."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "total_params_millions": total_params / 1e6,
    }


def load_checkpoint(
    model: nn.Module,
    checkpoint_path: str,
    device: torch.device,
    strict: bool = True,
) -> dict:
    """
    Load model weights from checkpoint.

    Args:
        model: Model instance
        checkpoint_path: Path to checkpoint file
        device: Device to load to
        strict: Whether to strictly enforce state dict matching

    Returns:
        Checkpoint dictionary (contains config, epoch, metrics, etc.)
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"], strict=strict)
    else:
        # Legacy format: checkpoint is just the state dict
        model.load_state_dict(checkpoint, strict=strict)

    return checkpoint


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict,
    config: dict,
    path: str,
) -> None:
    """
    Save model checkpoint with full training state.

    Args:
        model: Model instance
        optimizer: Optimizer instance
        epoch: Current epoch
        metrics: Dictionary of metrics
        config: Training configuration dictionary
        path: Output path for checkpoint
    """
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
        "config": config,
    }
    torch.save(checkpoint, path)
