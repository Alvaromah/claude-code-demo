"""
Dataset module for Braille segmentation.
Handles 2048x2048 full pages with on-the-fly patch extraction,
positive sampling to avoid empty patches, and albumentations augmentations.
"""

import os
import random
from typing import Optional, Tuple, List, Dict, Any

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .utils import load_image_grayscale, load_mask, normalize_grayscale


class BrailleSegmentationDataset(Dataset):
    """
    Dataset for Braille document segmentation.

    Loads full 2048x2048 pages and extracts random patches on-the-fly.
    Implements positive sampling to avoid patches with no braille dots.
    """

    def __init__(
        self,
        data_dir: str,
        patch_size: int = 768,
        mask_threshold: Optional[int] = None,
        transform: Optional[A.Compose] = None,
        is_train: bool = True,
        pos_patch_prob: float = 0.8,
        min_pos_pixels: int = 100,
        max_patch_tries: int = 10,
        replicate_channels: bool = False,
    ):
        """
        Args:
            data_dir: Directory containing 'images/' and 'masks/' subdirectories
            patch_size: Size of patches to extract (512 or 768 recommended)
            mask_threshold: Fixed threshold for mask binarization (None = Otsu)
            transform: Albumentations transform to apply
            is_train: If True, apply random patch sampling; if False, center crop
            pos_patch_prob: Probability of sampling patch near positive pixels
            min_pos_pixels: Minimum positive pixels for a valid patch
            max_patch_tries: Maximum attempts to find a valid patch
            replicate_channels: If True, replicate grayscale to 3 channels
        """
        self.data_dir = data_dir
        self.patch_size = patch_size
        self.mask_threshold = mask_threshold
        self.transform = transform
        self.is_train = is_train
        self.pos_patch_prob = pos_patch_prob
        self.min_pos_pixels = min_pos_pixels
        self.max_patch_tries = max_patch_tries
        self.replicate_channels = replicate_channels

        # Find image-mask pairs
        self.image_dir = os.path.join(data_dir, "images")
        self.mask_dir = os.path.join(data_dir, "masks")

        self.samples = self._find_pairs()

        if len(self.samples) == 0:
            raise ValueError(f"No image-mask pairs found in {data_dir}")

    def _find_pairs(self) -> List[Tuple[str, str]]:
        """Find matching image-mask pairs based on filename stems."""
        pairs = []

        if not os.path.exists(self.image_dir):
            return pairs

        image_files = os.listdir(self.image_dir)

        for img_file in image_files:
            # Get stem (filename without extension)
            stem = os.path.splitext(img_file)[0]
            img_path = os.path.join(self.image_dir, img_file)

            # Try different mask extensions
            for ext in [".jpg", ".JPG", ".jpeg", ".JPEG", ".png", ".PNG"]:
                mask_path = os.path.join(self.mask_dir, stem + ext)
                if os.path.exists(mask_path):
                    pairs.append((img_path, mask_path))
                    break

        return sorted(pairs)

    def __len__(self) -> int:
        return len(self.samples)

    def _get_positive_positions(self, mask: np.ndarray) -> np.ndarray:
        """Get coordinates of positive pixels in the mask."""
        # Downsample for efficiency (find approximate regions)
        scale = 4
        small = cv2.resize(
            mask, (mask.shape[1] // scale, mask.shape[0] // scale),
            interpolation=cv2.INTER_NEAREST
        )
        ys, xs = np.where(small > 0)
        # Scale back up
        return np.stack([ys * scale, xs * scale], axis=1)

    def _sample_patch_position(
        self,
        image_h: int,
        image_w: int,
        mask: np.ndarray
    ) -> Tuple[int, int]:
        """
        Sample a patch position using positive sampling strategy.

        With probability pos_patch_prob, sample near positive pixels.
        Otherwise, sample uniformly at random.
        Implements retry loop to avoid mostly-empty patches.
        """
        half_patch = self.patch_size // 2

        for attempt in range(self.max_patch_tries):
            if random.random() < self.pos_patch_prob:
                # Positive sampling: center patch on a region with dots
                pos_coords = self._get_positive_positions(mask)
                if len(pos_coords) > 0:
                    idx = random.randint(0, len(pos_coords) - 1)
                    center_y, center_x = pos_coords[idx]
                    # Add some jitter
                    center_y += random.randint(-half_patch // 2, half_patch // 2)
                    center_x += random.randint(-half_patch // 2, half_patch // 2)
                else:
                    # No positive pixels, fall back to random
                    center_y = random.randint(half_patch, image_h - half_patch - 1)
                    center_x = random.randint(half_patch, image_w - half_patch - 1)
            else:
                # Uniform random sampling
                center_y = random.randint(half_patch, image_h - half_patch - 1)
                center_x = random.randint(half_patch, image_w - half_patch - 1)

            # Convert to top-left corner
            y = max(0, min(center_y - half_patch, image_h - self.patch_size))
            x = max(0, min(center_x - half_patch, image_w - self.patch_size))

            # Check if patch has enough positive pixels
            patch_mask = mask[y:y + self.patch_size, x:x + self.patch_size]
            pos_count = np.sum(patch_mask > 0)

            if pos_count >= self.min_pos_pixels:
                return y, x

        # Fall back to last sampled position (accept even if few positives)
        return y, x

    def _extract_patch(
        self,
        image: np.ndarray,
        mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract a patch from image and mask."""
        h, w = image.shape[:2]

        if self.is_train:
            y, x = self._sample_patch_position(h, w, mask)
        else:
            # Center crop for validation
            y = (h - self.patch_size) // 2
            x = (w - self.patch_size) // 2

        # Ensure valid coordinates
        y = max(0, min(y, h - self.patch_size))
        x = max(0, min(x, w - self.patch_size))

        image_patch = image[y:y + self.patch_size, x:x + self.patch_size]
        mask_patch = mask[y:y + self.patch_size, x:x + self.patch_size]

        return image_patch, mask_patch

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_path, mask_path = self.samples[idx]

        # Load full-resolution images
        image = load_image_grayscale(img_path)
        mask = load_mask(mask_path, threshold=self.mask_threshold)

        # Ensure 2048x2048 (resize if different, but warn in training)
        if image.shape != (2048, 2048):
            image = cv2.resize(image, (2048, 2048), interpolation=cv2.INTER_AREA)
        if mask.shape != (2048, 2048):
            mask = cv2.resize(mask, (2048, 2048), interpolation=cv2.INTER_NEAREST)

        # Extract patch
        image_patch, mask_patch = self._extract_patch(image, mask)

        # Apply augmentations
        if self.transform is not None:
            augmented = self.transform(image=image_patch, mask=mask_patch)
            image_patch = augmented["image"]
            mask_patch = augmented["mask"]

        # Re-binarize mask after augmentation to ensure strict binary values
        # This handles any interpolation artifacts from augmentations
        mask_patch = (mask_patch > 127).astype(np.uint8) * 255

        # Normalize image to [0, 1]
        image_patch = normalize_grayscale(image_patch)

        # Convert mask to binary {0, 1} for loss computation
        mask_patch = (mask_patch > 0).astype(np.float32)

        # Convert to tensors
        # Shape: (1, H, W) for grayscale
        if self.replicate_channels:
            # Replicate to 3 channels for encoders requiring RGB
            image_tensor = torch.from_numpy(image_patch).unsqueeze(0).repeat(3, 1, 1)
        else:
            # True single-channel input
            image_tensor = torch.from_numpy(image_patch).unsqueeze(0)

        mask_tensor = torch.from_numpy(mask_patch).unsqueeze(0)

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "image_path": img_path,
        }


def get_train_transforms(patch_size: int = 768) -> A.Compose:
    """
    Get training augmentation pipeline.

    Includes realistic capture augmentations for braille documents:
    - Geometric: flips, rotations
    - Photometric: brightness, contrast, blur
    - Distortions: mild grid/elastic for paper warping
    - Shadow simulation
    """
    return A.Compose([
        # Geometric augmentations
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),

        # Slight rotation for capture variation (avoid large rotations)
        A.Rotate(limit=5, border_mode=cv2.BORDER_REFLECT_101, p=0.3),

        # Photometric augmentations
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ),

        # Blur augmentations (simulate focus issues)
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            A.MotionBlur(blur_limit=(3, 5), p=1.0),
        ], p=0.3),

        # Mild noise (simulate camera noise)
        A.GaussNoise(var_limit=(5.0, 25.0), p=0.2),

        # Mild distortion (simulate paper warping/wrinkles)
        A.OneOf([
            A.GridDistortion(
                num_steps=5,
                distort_limit=0.1,
                border_mode=cv2.BORDER_REFLECT_101,
                p=1.0
            ),
            A.ElasticTransform(
                alpha=50,
                sigma=10,
                border_mode=cv2.BORDER_REFLECT_101,
                p=1.0
            ),
        ], p=0.2),

        # Shadow simulation using RandomShadow or custom approach
        # RandomShadow simulates shadows that could appear on scanned documents
        A.RandomShadow(
            shadow_roi=(0, 0, 1, 1),
            num_shadows_lower=1,
            num_shadows_upper=2,
            shadow_dimension=5,
            p=0.3
        ),
    ])


def get_val_transforms() -> A.Compose:
    """Get validation transforms (minimal, just ensure consistent format)."""
    return A.Compose([
        # No augmentations for validation
    ])


def create_dataloaders(
    train_dir: str,
    val_dir: str,
    batch_size: int = 1,
    patch_size: int = 768,
    num_workers: int = 4,
    mask_threshold: Optional[int] = None,
    pos_patch_prob: float = 0.8,
    min_pos_pixels: int = 100,
    max_patch_tries: int = 10,
    replicate_channels: bool = False,
    seed: int = 42,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create training and validation dataloaders.

    Args:
        train_dir: Path to training data directory
        val_dir: Path to validation data directory
        batch_size: Batch size (typically 1 for 768 patches on most GPUs)
        patch_size: Patch size for extraction
        num_workers: Number of dataloader workers
        mask_threshold: Fixed mask binarization threshold (None = Otsu)
        pos_patch_prob: Probability of positive sampling
        min_pos_pixels: Minimum positive pixels per patch
        max_patch_tries: Maximum sampling attempts
        replicate_channels: Whether to replicate grayscale to 3 channels
        seed: Random seed for reproducibility

    Returns:
        Tuple of (train_loader, val_loader)
    """
    from .utils import worker_init_fn

    train_dataset = BrailleSegmentationDataset(
        data_dir=train_dir,
        patch_size=patch_size,
        mask_threshold=mask_threshold,
        transform=get_train_transforms(patch_size),
        is_train=True,
        pos_patch_prob=pos_patch_prob,
        min_pos_pixels=min_pos_pixels,
        max_patch_tries=max_patch_tries,
        replicate_channels=replicate_channels,
    )

    val_dataset = BrailleSegmentationDataset(
        data_dir=val_dir,
        patch_size=patch_size,
        mask_threshold=mask_threshold,
        transform=get_val_transforms(),
        is_train=False,  # Center crop for validation
        replicate_channels=replicate_channels,
    )

    # Generator for reproducible shuffling
    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=worker_init_fn,
        generator=g,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        worker_init_fn=worker_init_fn,
    )

    return train_loader, val_loader
