"""
Training script for Braille segmentation model.

Features:
- Patch-based training from 2048x2048 full pages
- AMP (Automatic Mixed Precision) on GPU
- Weights & Biases logging
- Configurable encoder and training parameters
- Fast dev run mode for debugging on CPU
- Reproducible training with seeding
"""

import argparse
import os
import sys
from datetime import datetime
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm
import wandb
import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import create_dataloaders
from src.model import create_model, get_model_info, save_checkpoint, load_checkpoint
from src.losses import BCEDiceLoss
from src.metrics import MetricAccumulator, format_metrics
from src.utils import set_seed, get_device, get_git_hash


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Braille segmentation model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data paths
    parser.add_argument("--train_dir", type=str, default="data/train",
                        help="Path to training data directory")
    parser.add_argument("--val_dir", type=str, default="data/val",
                        help="Path to validation data directory")
    parser.add_argument("--out_dir", type=str, default="checkpoints",
                        help="Output directory for checkpoints")

    # Training parameters
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size (1 recommended for 768 patches)")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4,
                        help="Weight decay for optimizer")
    parser.add_argument("--patch_size", type=int, default=768, choices=[512, 768],
                        help="Patch size for training (512 or 768)")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of dataloader workers")
    parser.add_argument("--grad_accum_steps", type=int, default=1,
                        help="Gradient accumulation steps (simulate larger batch)")

    # Model parameters
    parser.add_argument("--encoder_name", type=str, default="resnet50",
                        help="Encoder backbone (e.g., resnet34, resnet50, efficientnet-b0)")
    parser.add_argument("--architecture", type=str, default="unet",
                        choices=["unet", "unetplusplus"],
                        help="Model architecture")
    parser.add_argument("--in_channels", type=int, default=1,
                        help="Input channels (1=grayscale, 3=RGB replicated)")

    # Patch sampling parameters
    parser.add_argument("--pos_patch_prob", type=float, default=0.8,
                        help="Probability of sampling patch near positive pixels")
    parser.add_argument("--min_pos_pixels", type=int, default=100,
                        help="Minimum positive pixels for valid patch")
    parser.add_argument("--max_patch_tries", type=int, default=10,
                        help="Maximum attempts to find valid patch")
    parser.add_argument("--mask_threshold", type=int, default=None,
                        help="Fixed mask binarization threshold (None=Otsu)")

    # Device and reproducibility
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cpu", "cuda"],
                        help="Device for training")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")

    # Debug mode
    parser.add_argument("--fast_dev_run", action="store_true",
                        help="Run quick debug iteration (10 train + 2 val batches)")

    # Weights & Biases
    parser.add_argument("--wandb_project", type=str, default="braille-segmentation",
                        help="W&B project name")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                        help="W&B run name (auto-generated if None)")

    # Resume training
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")

    return parser.parse_args()


def train_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[GradScaler],
    use_amp: bool,
    grad_accum_steps: int = 1,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    """Run one training epoch."""
    model.train()
    metric_acc = MetricAccumulator()

    pbar = tqdm(dataloader, desc="Training", leave=False)
    optimizer.zero_grad()

    for batch_idx, batch in enumerate(pbar):
        if max_batches and batch_idx >= max_batches:
            break

        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        # Forward pass with optional AMP
        if use_amp:
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, masks)
                loss = loss / grad_accum_steps
        else:
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss = loss / grad_accum_steps

        # Backward pass
        if use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        # Optimizer step (with gradient accumulation)
        if (batch_idx + 1) % grad_accum_steps == 0:
            if use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()

        # Update metrics (use unscaled loss)
        actual_loss = loss.item() * grad_accum_steps
        metric_acc.update(outputs.detach(), masks, actual_loss)

        pbar.set_postfix({"loss": f"{actual_loss:.4f}"})

    return metric_acc.compute()


@torch.no_grad()
def validate_epoch(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    """Run validation epoch."""
    model.eval()
    metric_acc = MetricAccumulator()

    pbar = tqdm(dataloader, desc="Validation", leave=False)

    for batch_idx, batch in enumerate(pbar):
        if max_batches and batch_idx >= max_batches:
            break

        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        if use_amp:
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, masks)
        else:
            outputs = model(images)
            loss = criterion(outputs, masks)

        metric_acc.update(outputs, masks, loss.item())
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return metric_acc.compute()


def log_sample_predictions(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    num_samples: int = 4,
) -> None:
    """Log sample predictions to wandb."""
    model.eval()
    samples_logged = 0

    with torch.no_grad():
        for batch in dataloader:
            if samples_logged >= num_samples:
                break

            images = batch["image"].to(device)
            masks = batch["mask"].to(device)

            if use_amp:
                with autocast():
                    outputs = model(images)
            else:
                outputs = model(images)

            # Process each sample in batch
            for i in range(images.shape[0]):
                if samples_logged >= num_samples:
                    break

                # Get numpy arrays
                img = images[i, 0].cpu().numpy()  # (H, W)
                gt = masks[i, 0].cpu().numpy()  # (H, W)
                pred_prob = torch.sigmoid(outputs[i, 0]).cpu().numpy()
                pred_binary = (pred_prob > 0.5).astype(np.float32)

                # Create wandb images
                wandb.log({
                    f"samples/input_{samples_logged}": wandb.Image(
                        img, caption=f"Input (epoch {epoch})"
                    ),
                    f"samples/ground_truth_{samples_logged}": wandb.Image(
                        gt, caption=f"Ground Truth (epoch {epoch})"
                    ),
                    f"samples/prediction_{samples_logged}": wandb.Image(
                        pred_binary, caption=f"Prediction (epoch {epoch})"
                    ),
                    f"samples/prediction_prob_{samples_logged}": wandb.Image(
                        pred_prob, caption=f"Prediction Prob (epoch {epoch})"
                    ),
                }, step=epoch)

                samples_logged += 1


def main():
    args = parse_args()

    # Setup reproducibility
    set_seed(args.seed)

    # Get device
    device = get_device(args.device)
    use_amp = device.type == "cuda"
    print(f"Using device: {device} | AMP: {use_amp}")

    # Handle replicate_channels based on in_channels
    replicate_channels = args.in_channels == 3

    # Create dataloaders
    print("Creating dataloaders...")
    train_loader, val_loader = create_dataloaders(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        batch_size=args.batch_size,
        patch_size=args.patch_size,
        num_workers=args.num_workers if not args.fast_dev_run else 0,
        mask_threshold=args.mask_threshold,
        pos_patch_prob=args.pos_patch_prob,
        min_pos_pixels=args.min_pos_pixels,
        max_patch_tries=args.max_patch_tries,
        replicate_channels=replicate_channels,
        seed=args.seed,
    )
    print(f"Train samples: {len(train_loader.dataset)} | Val samples: {len(val_loader.dataset)}")

    # Create model
    print(f"Creating model: {args.architecture} with {args.encoder_name} encoder...")
    model = create_model(
        encoder_name=args.encoder_name,
        in_channels=args.in_channels,
        architecture=args.architecture,
    )
    model = model.to(device)

    model_info = get_model_info(model)
    print(f"Model parameters: {model_info['total_params_millions']:.2f}M")

    # Loss and optimizer
    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    # AMP scaler
    scaler = GradScaler() if use_amp else None

    # Resume from checkpoint
    start_epoch = 0
    best_dice = 0.0
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = load_checkpoint(model, args.resume, device)
        start_epoch = checkpoint.get("epoch", 0) + 1
        best_dice = checkpoint.get("metrics", {}).get("dice", 0.0)
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    # Build config dict for logging and checkpoint
    config = vars(args).copy()
    config["git_hash"] = get_git_hash()
    config["model_params"] = model_info["total_parameters"]

    # Initialize wandb
    run_name = args.wandb_run_name or f"{args.encoder_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    wandb.init(
        project=args.wandb_project,
        name=run_name,
        config=config,
        mode="disabled" if args.fast_dev_run else "online",
    )

    # Create output directory
    os.makedirs(args.out_dir, exist_ok=True)

    # Fast dev run limits
    train_max_batches = 10 if args.fast_dev_run else None
    val_max_batches = 2 if args.fast_dev_run else None
    num_epochs = 2 if args.fast_dev_run else args.epochs

    print(f"\nStarting training for {num_epochs} epochs...")
    if args.fast_dev_run:
        print("*** FAST DEV RUN MODE - limited batches ***")

    # Training loop
    for epoch in range(start_epoch, num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")

        # Train
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device,
            scaler, use_amp, args.grad_accum_steps, train_max_batches,
        )
        print(f"Train: {format_metrics(train_metrics)}")

        # Validate
        val_metrics = validate_epoch(
            model, val_loader, criterion, device, use_amp, val_max_batches,
        )
        print(f"Val:   {format_metrics(val_metrics)}")

        # Update scheduler
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # Log to wandb
        wandb.log({
            "epoch": epoch + 1,
            "train/loss": train_metrics.get("loss", 0),
            "train/dice": train_metrics["dice"],
            "train/iou": train_metrics["iou"],
            "train/precision": train_metrics["precision"],
            "train/recall": train_metrics["recall"],
            "val/loss": val_metrics.get("loss", 0),
            "val/dice": val_metrics["dice"],
            "val/iou": val_metrics["iou"],
            "val/precision": val_metrics["precision"],
            "val/recall": val_metrics["recall"],
            "learning_rate": current_lr,
        }, step=epoch + 1)

        # Log sample predictions periodically
        if (epoch + 1) % 5 == 0 or epoch == 0:
            log_sample_predictions(
                model, val_loader, device, use_amp, epoch + 1, num_samples=4
            )

        # Save best checkpoint
        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            best_path = os.path.join(args.out_dir, "best_model.pth")
            save_checkpoint(
                model, optimizer, epoch,
                metrics=val_metrics, config=config, path=best_path,
            )
            print(f"New best model saved! Dice: {best_dice:.4f}")
            wandb.run.summary["best_dice"] = best_dice
            wandb.run.summary["best_epoch"] = epoch + 1

        # Save periodic checkpoint
        if (epoch + 1) % 10 == 0:
            ckpt_path = os.path.join(args.out_dir, f"checkpoint_epoch_{epoch + 1}.pth")
            save_checkpoint(
                model, optimizer, epoch,
                metrics=val_metrics, config=config, path=ckpt_path,
            )

    # Save final checkpoint
    final_path = os.path.join(args.out_dir, "final_model.pth")
    save_checkpoint(
        model, optimizer, num_epochs - 1,
        metrics=val_metrics, config=config, path=final_path,
    )

    print(f"\nTraining complete! Best Dice: {best_dice:.4f}")
    print(f"Best model saved to: {os.path.join(args.out_dir, 'best_model.pth')}")

    wandb.finish()


if __name__ == "__main__":
    main()
