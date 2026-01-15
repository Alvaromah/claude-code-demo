"""
Data inspection and visualization tool for Braille segmentation.

Visualizes augmented patches and binarized masks to verify:
- Mask binarization is working correctly
- Augmentations are appropriate
- Positive sampling is functioning
- Data quality is acceptable

Can log visualizations to wandb for remote inspection.
"""

import argparse
import os
import sys
from typing import Optional

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import BrailleSegmentationDataset, get_train_transforms, get_val_transforms
from src.utils import load_image_grayscale, load_mask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize dataset samples and augmentations",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--data_dir", type=str, default="data/train",
                        help="Path to data directory")
    parser.add_argument("--output_dir", type=str, default="outputs/visualizations",
                        help="Output directory for visualizations")
    parser.add_argument("--num_samples", type=int, default=10,
                        help="Number of samples to visualize")
    parser.add_argument("--patch_size", type=int, default=768,
                        help="Patch size for visualization")
    parser.add_argument("--mask_threshold", type=int, default=None,
                        help="Fixed mask binarization threshold (None=Otsu)")
    parser.add_argument("--show_augmented", action="store_true",
                        help="Show augmented patches")
    parser.add_argument("--wandb_project", type=str, default=None,
                        help="Log to wandb project (None=skip wandb)")

    return parser.parse_args()


def create_overlay(image: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Create an overlay visualization of mask on image."""
    # Ensure image is 3-channel
    if len(image.shape) == 2:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        image_rgb = image.copy()

    # Ensure mask is binary uint8
    if mask.dtype != np.uint8:
        mask = (mask * 255).astype(np.uint8)
    if mask.max() <= 1:
        mask = mask * 255

    # Create colored mask (red for positive regions)
    mask_colored = np.zeros_like(image_rgb)
    mask_colored[:, :, 2] = mask  # Red channel

    # Blend
    overlay = cv2.addWeighted(image_rgb, 1 - alpha, mask_colored, alpha, 0)
    return overlay


def visualize_mask_binarization(
    data_dir: str,
    output_dir: str,
    mask_threshold: Optional[int] = None,
    num_samples: int = 5,
) -> None:
    """Visualize mask binarization to verify it works correctly."""
    os.makedirs(output_dir, exist_ok=True)

    mask_dir = os.path.join(data_dir, "masks")
    image_dir = os.path.join(data_dir, "images")

    mask_files = os.listdir(mask_dir)[:num_samples]

    for i, mask_file in enumerate(mask_files):
        mask_path = os.path.join(mask_dir, mask_file)

        # Load raw mask
        raw_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if raw_mask is None:
            continue

        # Binarize mask
        binary_mask = load_mask(mask_path, threshold=mask_threshold)

        # Try to find corresponding image
        stem = os.path.splitext(mask_file)[0]
        image = None
        for ext in [".jpg", ".jpeg", ".png", ".JPG", ".PNG"]:
            img_path = os.path.join(image_dir, stem + ext)
            if os.path.exists(img_path):
                image = load_image_grayscale(img_path)
                break

        # Create figure
        fig, axes = plt.subplots(1, 4 if image is not None else 3, figsize=(16, 4))

        if image is not None:
            axes[0].imshow(image, cmap="gray")
            axes[0].set_title("Input Image")
            axes[0].axis("off")
            ax_offset = 1
        else:
            ax_offset = 0

        axes[ax_offset].imshow(raw_mask, cmap="gray")
        axes[ax_offset].set_title(f"Raw Mask (JPG)\nmin={raw_mask.min()}, max={raw_mask.max()}")
        axes[ax_offset].axis("off")

        axes[ax_offset + 1].imshow(binary_mask, cmap="gray")
        axes[ax_offset + 1].set_title(f"Binarized Mask\npositive pixels: {np.sum(binary_mask > 0)}")
        axes[ax_offset + 1].axis("off")

        # Histogram of raw mask values
        axes[ax_offset + 2].hist(raw_mask.flatten(), bins=50, color="blue", alpha=0.7)
        axes[ax_offset + 2].set_title("Pixel Value Distribution")
        axes[ax_offset + 2].set_xlabel("Pixel Value")
        axes[ax_offset + 2].set_ylabel("Count")

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"binarization_{i}.png"), dpi=150)
        plt.close()

    print(f"Saved binarization visualizations to {output_dir}")


def visualize_patches(
    data_dir: str,
    output_dir: str,
    patch_size: int = 768,
    mask_threshold: Optional[int] = None,
    num_samples: int = 10,
    show_augmented: bool = True,
) -> None:
    """Visualize extracted patches and augmentations."""
    os.makedirs(output_dir, exist_ok=True)

    # Create datasets
    train_dataset = BrailleSegmentationDataset(
        data_dir=data_dir,
        patch_size=patch_size,
        mask_threshold=mask_threshold,
        transform=get_train_transforms(patch_size) if show_augmented else None,
        is_train=True,
    )

    print(f"Dataset has {len(train_dataset)} samples")

    for i in range(min(num_samples, len(train_dataset))):
        sample = train_dataset[i]

        image = sample["image"].squeeze().numpy()  # (H, W)
        mask = sample["mask"].squeeze().numpy()  # (H, W)

        # Convert to uint8 for visualization
        image_uint8 = (image * 255).astype(np.uint8)
        mask_uint8 = (mask * 255).astype(np.uint8)

        # Create overlay
        overlay = create_overlay(image_uint8, mask_uint8)

        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        axes[0].imshow(image_uint8, cmap="gray")
        axes[0].set_title("Input Patch")
        axes[0].axis("off")

        axes[1].imshow(mask_uint8, cmap="gray")
        pos_pixels = np.sum(mask > 0)
        axes[1].set_title(f"Mask ({pos_pixels} positive pixels)")
        axes[1].axis("off")

        axes[2].imshow(overlay)
        axes[2].set_title("Overlay")
        axes[2].axis("off")

        aug_str = "augmented" if show_augmented else "raw"
        plt.suptitle(f"Sample {i} ({aug_str})")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"patch_{aug_str}_{i}.png"), dpi=150)
        plt.close()

    print(f"Saved patch visualizations to {output_dir}")


def visualize_augmentation_variety(
    data_dir: str,
    output_dir: str,
    patch_size: int = 768,
    mask_threshold: Optional[int] = None,
    num_variations: int = 6,
) -> None:
    """Show multiple augmented versions of the same sample."""
    os.makedirs(output_dir, exist_ok=True)

    # Create dataset with augmentations
    dataset = BrailleSegmentationDataset(
        data_dir=data_dir,
        patch_size=patch_size,
        mask_threshold=mask_threshold,
        transform=get_train_transforms(patch_size),
        is_train=True,
    )

    if len(dataset) == 0:
        print("No samples found")
        return

    # Get multiple augmented versions of first sample
    fig, axes = plt.subplots(2, num_variations, figsize=(3 * num_variations, 6))

    for i in range(num_variations):
        sample = dataset[0]  # Same sample, different augmentation
        image = sample["image"].squeeze().numpy()
        mask = sample["mask"].squeeze().numpy()

        image_uint8 = (image * 255).astype(np.uint8)
        mask_uint8 = (mask * 255).astype(np.uint8)

        axes[0, i].imshow(image_uint8, cmap="gray")
        axes[0, i].set_title(f"Augmentation {i + 1}")
        axes[0, i].axis("off")

        axes[1, i].imshow(mask_uint8, cmap="gray")
        axes[1, i].set_title(f"Positive: {np.sum(mask > 0)}")
        axes[1, i].axis("off")

    plt.suptitle("Augmentation Variety (Same Source Image)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "augmentation_variety.png"), dpi=150)
    plt.close()

    print(f"Saved augmentation variety visualization to {output_dir}")


def log_to_wandb(
    data_dir: str,
    wandb_project: str,
    patch_size: int = 768,
    mask_threshold: Optional[int] = None,
    num_samples: int = 10,
) -> None:
    """Log sample visualizations to wandb."""
    import wandb

    wandb.init(project=wandb_project, name="data_inspection", job_type="visualization")

    dataset = BrailleSegmentationDataset(
        data_dir=data_dir,
        patch_size=patch_size,
        mask_threshold=mask_threshold,
        transform=get_train_transforms(patch_size),
        is_train=True,
    )

    images = []
    for i in range(min(num_samples, len(dataset))):
        sample = dataset[i]
        image = sample["image"].squeeze().numpy()
        mask = sample["mask"].squeeze().numpy()

        image_uint8 = (image * 255).astype(np.uint8)
        mask_uint8 = (mask * 255).astype(np.uint8)
        overlay = create_overlay(image_uint8, mask_uint8)

        # Log individual images
        wandb.log({
            f"inspection/sample_{i}_input": wandb.Image(image_uint8, caption=f"Input {i}"),
            f"inspection/sample_{i}_mask": wandb.Image(mask_uint8, caption=f"Mask {i}"),
            f"inspection/sample_{i}_overlay": wandb.Image(overlay, caption=f"Overlay {i}"),
        })

    # Log dataset statistics
    wandb.run.summary["num_samples"] = len(dataset)
    wandb.run.summary["patch_size"] = patch_size

    wandb.finish()
    print("Logged visualizations to wandb")


def main():
    args = parse_args()

    print("=" * 60)
    print("Braille Segmentation - Data Visualization")
    print("=" * 60)

    # Visualize mask binarization
    print("\n1. Visualizing mask binarization...")
    visualize_mask_binarization(
        args.data_dir,
        os.path.join(args.output_dir, "binarization"),
        mask_threshold=args.mask_threshold,
        num_samples=5,
    )

    # Visualize raw patches (no augmentation)
    print("\n2. Visualizing raw patches...")
    visualize_patches(
        args.data_dir,
        os.path.join(args.output_dir, "patches_raw"),
        patch_size=args.patch_size,
        mask_threshold=args.mask_threshold,
        num_samples=args.num_samples,
        show_augmented=False,
    )

    # Visualize augmented patches
    if args.show_augmented:
        print("\n3. Visualizing augmented patches...")
        visualize_patches(
            args.data_dir,
            os.path.join(args.output_dir, "patches_augmented"),
            patch_size=args.patch_size,
            mask_threshold=args.mask_threshold,
            num_samples=args.num_samples,
            show_augmented=True,
        )

        print("\n4. Visualizing augmentation variety...")
        visualize_augmentation_variety(
            args.data_dir,
            os.path.join(args.output_dir, "augmentation_variety"),
            patch_size=args.patch_size,
            mask_threshold=args.mask_threshold,
        )

    # Log to wandb if requested
    if args.wandb_project:
        print(f"\n5. Logging to wandb project: {args.wandb_project}...")
        log_to_wandb(
            args.data_dir,
            args.wandb_project,
            patch_size=args.patch_size,
            mask_threshold=args.mask_threshold,
            num_samples=args.num_samples,
        )

    print("\nVisualization complete!")
    print(f"Output saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
