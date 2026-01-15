"""
Utility functions for Braille segmentation training and inference.
Includes seeding, image I/O, tiling helpers, and weight window generation.
"""

import os
import random
import subprocess
from typing import Optional, Tuple, List, Generator

import cv2
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # Enable deterministic algorithms where possible
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int) -> None:
    """Initialize worker with unique seed for reproducibility in DataLoader."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_git_hash() -> Optional[str]:
    """Get current git commit hash, or None if not in a git repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            return result.stdout.strip()[:8]
    except Exception:
        pass
    return None


def get_device(device_arg: str = "auto") -> torch.device:
    """
    Get PyTorch device based on argument.

    Args:
        device_arg: "auto", "cpu", or "cuda"

    Returns:
        torch.device object
    """
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


# --- Image I/O ---

def load_image_grayscale(path: str) -> np.ndarray:
    """
    Load an image as grayscale (single channel).

    Args:
        path: Path to image file

    Returns:
        Grayscale image as uint8 array with shape (H, W)
    """
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return img


def load_mask(path: str, threshold: Optional[int] = None) -> np.ndarray:
    """
    Load a mask and binarize it. Handles JPG masks that may not be perfectly binary.

    Args:
        path: Path to mask file
        threshold: Fixed threshold value. If None, uses Otsu's method.

    Returns:
        Binary mask as uint8 array with values {0, 255}
    """
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not load mask: {path}")

    if threshold is not None:
        # Use fixed threshold
        _, binary = cv2.threshold(mask, threshold, 255, cv2.THRESH_BINARY)
    else:
        # Use Otsu's method for automatic threshold selection
        _, binary = cv2.threshold(mask, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return binary


def save_mask_png(mask: np.ndarray, path: str) -> None:
    """
    Save a binary mask as PNG with values 0 and 255.

    Args:
        mask: Binary mask array (any dtype, will be converted)
        path: Output path (should end with .png)
    """
    # Ensure binary values are 0 and 255
    if mask.dtype == np.float32 or mask.dtype == np.float64:
        mask = (mask > 0.5).astype(np.uint8) * 255
    elif mask.max() <= 1:
        mask = mask.astype(np.uint8) * 255
    else:
        mask = mask.astype(np.uint8)

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cv2.imwrite(path, mask)


# --- Tiling Utilities ---

def compute_tile_positions(
    image_size: Tuple[int, int],
    tile_size: int,
    overlap: float = 0.25
) -> List[Tuple[int, int]]:
    """
    Compute tile positions for sliding window inference with overlap.

    Args:
        image_size: (height, width) of the image
        tile_size: Size of square tiles
        overlap: Fraction of overlap between tiles (0 to 1)

    Returns:
        List of (y, x) positions for top-left corner of each tile
    """
    h, w = image_size
    stride = int(tile_size * (1 - overlap))
    stride = max(stride, 1)  # Ensure stride is at least 1

    positions = []
    y = 0
    while y < h:
        x = 0
        while x < w:
            positions.append((y, x))
            x += stride
            if x >= w and x - stride + tile_size < w:
                # Ensure last column covers edge
                x = max(0, w - tile_size)
                if (y, x) not in positions:
                    positions.append((y, x))
                break
        y += stride
        if y >= h and y - stride + tile_size < h:
            # Ensure last row covers edge
            y = max(0, h - tile_size)
            # Re-do this row
            x = 0
            while x < w:
                if (y, x) not in positions:
                    positions.append((y, x))
                x += stride
                if x >= w and x - stride + tile_size < w:
                    x = max(0, w - tile_size)
                    if (y, x) not in positions:
                        positions.append((y, x))
                    break
            break

    return positions


def generate_2d_window(size: int, window_type: str = "hann") -> np.ndarray:
    """
    Generate a 2D weight window for seamless tile blending.

    Args:
        size: Size of the square window
        window_type: "hann", "gaussian", or "uniform"

    Returns:
        2D weight array of shape (size, size)
    """
    if window_type == "uniform":
        return np.ones((size, size), dtype=np.float32)

    if window_type == "hann":
        # Create 1D Hann window and outer product for 2D
        window_1d = np.hanning(size).astype(np.float32)
        window_2d = np.outer(window_1d, window_1d)
    elif window_type == "gaussian":
        # Create Gaussian window
        sigma = size / 6  # 3 sigma at edges
        center = size / 2
        y, x = np.ogrid[:size, :size]
        window_2d = np.exp(-((x - center)**2 + (y - center)**2) / (2 * sigma**2))
        window_2d = window_2d.astype(np.float32)
    else:
        raise ValueError(f"Unknown window type: {window_type}")

    # Avoid zeros at edges (can cause division issues)
    window_2d = np.clip(window_2d, 1e-6, 1.0)
    return window_2d


def pad_image_for_tiling(
    image: np.ndarray,
    tile_size: int,
    mode: str = "reflect"
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Pad image so its dimensions are compatible with tiling.

    Args:
        image: Input image (H, W) or (H, W, C)
        tile_size: Size of tiles
        mode: Padding mode for cv2.copyMakeBorder

    Returns:
        Tuple of (padded_image, (top, bottom, left, right) padding amounts)
    """
    h, w = image.shape[:2]

    # Calculate padding needed
    pad_h = (tile_size - h % tile_size) % tile_size
    pad_w = (tile_size - w % tile_size) % tile_size

    # Distribute padding evenly
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left

    if pad_h > 0 or pad_w > 0:
        border_mode = {
            "reflect": cv2.BORDER_REFLECT_101,
            "replicate": cv2.BORDER_REPLICATE,
            "constant": cv2.BORDER_CONSTANT
        }.get(mode, cv2.BORDER_REFLECT_101)

        image = cv2.copyMakeBorder(image, top, bottom, left, right, border_mode)

    return image, (top, bottom, left, right)


def extract_tile(
    image: np.ndarray,
    y: int,
    x: int,
    tile_size: int
) -> np.ndarray:
    """Extract a tile from an image, handling boundary conditions."""
    h, w = image.shape[:2]

    # Clamp coordinates
    y_end = min(y + tile_size, h)
    x_end = min(x + tile_size, w)
    y_start = max(0, y)
    x_start = max(0, x)

    tile = image[y_start:y_end, x_start:x_end]

    # Pad if needed (for edge tiles)
    pad_bottom = tile_size - tile.shape[0]
    pad_right = tile_size - tile.shape[1]

    if pad_bottom > 0 or pad_right > 0:
        if len(tile.shape) == 3:
            tile = np.pad(tile, ((0, pad_bottom), (0, pad_right), (0, 0)), mode="reflect")
        else:
            tile = np.pad(tile, ((0, pad_bottom), (0, pad_right)), mode="reflect")

    return tile


# --- Morphological Post-processing ---

def remove_small_components(
    binary_mask: np.ndarray,
    min_area: int = 10
) -> np.ndarray:
    """
    Remove connected components smaller than min_area.

    Args:
        binary_mask: Binary mask with values {0, 255} or {0, 1}
        min_area: Minimum area in pixels to keep

    Returns:
        Cleaned binary mask
    """
    if binary_mask.max() <= 1:
        binary_mask = (binary_mask * 255).astype(np.uint8)
    else:
        binary_mask = binary_mask.astype(np.uint8)

    # Find connected components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )

    # Create output mask
    output = np.zeros_like(binary_mask)

    # Keep components larger than min_area (skip background label 0)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            output[labels == i] = 255

    return output


def apply_morphology(
    binary_mask: np.ndarray,
    open_kernel: int = 0,
    close_kernel: int = 0
) -> np.ndarray:
    """
    Apply morphological opening and/or closing.

    Args:
        binary_mask: Binary mask
        open_kernel: Kernel size for opening (0 to skip)
        close_kernel: Kernel size for closing (0 to skip)

    Returns:
        Processed mask
    """
    if binary_mask.max() <= 1:
        binary_mask = (binary_mask * 255).astype(np.uint8)
    else:
        binary_mask = binary_mask.astype(np.uint8)

    if open_kernel > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (open_kernel, open_kernel)
        )
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)

    if close_kernel > 0:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (close_kernel, close_kernel)
        )
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    return binary_mask


# --- Normalization ---

def normalize_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Normalize grayscale image to [0, 1] range.

    Args:
        image: Input image (uint8, 0-255)

    Returns:
        Normalized image (float32, 0-1)
    """
    return image.astype(np.float32) / 255.0


def denormalize_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Convert normalized image back to uint8.

    Args:
        image: Normalized image (float32, 0-1)

    Returns:
        Denormalized image (uint8, 0-255)
    """
    return (np.clip(image, 0, 1) * 255).astype(np.uint8)
