"""
Inference script for Braille segmentation model.

Features:
- Sliding-window tiling for full-resolution inference
- Weighted blending for seamless stitching
- Batched tile processing for speed
- Post-processing: threshold, morphology, small component removal
- Supports arbitrary input sizes
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np
import torch
from torch.cuda.amp import autocast
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import create_model, load_checkpoint
from src.utils import (
    get_device,
    load_image_grayscale,
    save_mask_png,
    compute_tile_positions,
    generate_2d_window,
    extract_tile,
    remove_small_components,
    apply_morphology,
    normalize_grayscale,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run inference on braille images",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Input/output
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--input", type=str, required=True,
                        help="Input image path or directory")
    parser.add_argument("--output", type=str, required=True,
                        help="Output path or directory")

    # Tiling parameters
    parser.add_argument("--tile_size", type=int, default=768,
                        help="Tile size for inference")
    parser.add_argument("--overlap", type=float, default=0.25,
                        help="Overlap fraction between tiles (0-1)")
    parser.add_argument("--batch_tiles", type=int, default=4,
                        help="Number of tiles to process in parallel")

    # Thresholding
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Probability threshold for binarization")

    # Post-processing
    parser.add_argument("--min_area", type=int, default=0,
                        help="Remove components smaller than this (0=disabled)")
    parser.add_argument("--morph_open", type=int, default=0,
                        help="Morphological opening kernel size (0=disabled)")
    parser.add_argument("--morph_close", type=int, default=0,
                        help="Morphological closing kernel size (0=disabled)")

    # Device
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cpu", "cuda"],
                        help="Device for inference")

    # Window type for blending
    parser.add_argument("--window_type", type=str, default="hann",
                        choices=["hann", "gaussian", "uniform"],
                        help="Window type for tile blending")

    return parser.parse_args()


class TiledInference:
    """
    Handles tiled inference with weighted blending for seamless output.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        tile_size: int = 768,
        overlap: float = 0.25,
        batch_tiles: int = 4,
        window_type: str = "hann",
        in_channels: int = 1,
    ):
        self.model = model
        self.device = device
        self.tile_size = tile_size
        self.overlap = overlap
        self.batch_tiles = batch_tiles
        self.in_channels = in_channels

        # Generate weight window for blending
        self.weight_window = generate_2d_window(tile_size, window_type)

        # Check for AMP support
        self.use_amp = device.type == "cuda"

    def preprocess_tile(self, tile: np.ndarray) -> torch.Tensor:
        """Convert tile to model input tensor."""
        # Normalize to [0, 1]
        tile = normalize_grayscale(tile)

        # Convert to tensor: (1, H, W) or (3, H, W)
        if self.in_channels == 1:
            tensor = torch.from_numpy(tile).unsqueeze(0).unsqueeze(0)
        else:
            # Replicate to 3 channels
            tensor = torch.from_numpy(tile).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)

        return tensor

    @torch.no_grad()
    def process_tiles(self, tiles: List[np.ndarray]) -> List[np.ndarray]:
        """Process a batch of tiles through the model."""
        if not tiles:
            return []

        # Stack tiles into batch
        batch = torch.cat([self.preprocess_tile(t) for t in tiles], dim=0)
        batch = batch.to(self.device)

        # Run inference
        if self.use_amp:
            with autocast():
                outputs = self.model(batch)
        else:
            outputs = self.model(batch)

        # Apply sigmoid to get probabilities
        probs = torch.sigmoid(outputs)

        # Convert back to numpy
        results = []
        for i in range(probs.shape[0]):
            prob_map = probs[i, 0].cpu().numpy()
            results.append(prob_map)

        return results

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """
        Run tiled inference on an image.

        Args:
            image: Grayscale image (H, W)

        Returns:
            Probability map (H, W) with values in [0, 1]
        """
        self.model.eval()
        h, w = image.shape[:2]

        # Compute tile positions
        positions = compute_tile_positions((h, w), self.tile_size, self.overlap)

        # Initialize output accumulator and weight accumulator
        output_sum = np.zeros((h, w), dtype=np.float32)
        weight_sum = np.zeros((h, w), dtype=np.float32)

        # Process tiles in batches
        tiles_batch = []
        positions_batch = []

        for pos in tqdm(positions, desc="Processing tiles", leave=False):
            y, x = pos
            tile = extract_tile(image, y, x, self.tile_size)
            tiles_batch.append(tile)
            positions_batch.append(pos)

            if len(tiles_batch) >= self.batch_tiles:
                # Process batch
                results = self.process_tiles(tiles_batch)

                # Add to output with weighted blending
                for (py, px), result in zip(positions_batch, results):
                    # Determine actual region (handle edges)
                    y_end = min(py + self.tile_size, h)
                    x_end = min(px + self.tile_size, w)
                    tile_h = y_end - py
                    tile_w = x_end - px

                    # Apply weights
                    weight = self.weight_window[:tile_h, :tile_w]
                    output_sum[py:y_end, px:x_end] += result[:tile_h, :tile_w] * weight
                    weight_sum[py:y_end, px:x_end] += weight

                tiles_batch = []
                positions_batch = []

        # Process remaining tiles
        if tiles_batch:
            results = self.process_tiles(tiles_batch)
            for (py, px), result in zip(positions_batch, results):
                y_end = min(py + self.tile_size, h)
                x_end = min(px + self.tile_size, w)
                tile_h = y_end - py
                tile_w = x_end - px

                weight = self.weight_window[:tile_h, :tile_w]
                output_sum[py:y_end, px:x_end] += result[:tile_h, :tile_w] * weight
                weight_sum[py:y_end, px:x_end] += weight

        # Normalize by weight sum (avoid division by zero)
        weight_sum = np.maximum(weight_sum, 1e-6)
        prob_map = output_sum / weight_sum

        return prob_map


def postprocess(
    prob_map: np.ndarray,
    threshold: float = 0.5,
    min_area: int = 0,
    morph_open: int = 0,
    morph_close: int = 0,
) -> np.ndarray:
    """
    Apply post-processing to probability map.

    Args:
        prob_map: Probability map (H, W) with values in [0, 1]
        threshold: Binarization threshold
        min_area: Minimum area for connected components (0=disabled)
        morph_open: Morphological opening kernel size (0=disabled)
        morph_close: Morphological closing kernel size (0=disabled)

    Returns:
        Binary mask (H, W) with values {0, 255}
    """
    # Threshold to binary
    binary = (prob_map > threshold).astype(np.uint8) * 255

    # Morphological operations
    if morph_open > 0 or morph_close > 0:
        binary = apply_morphology(binary, morph_open, morph_close)

    # Remove small components
    if min_area > 0:
        binary = remove_small_components(binary, min_area)

    return binary


def process_single_image(
    input_path: str,
    output_path: str,
    inference: TiledInference,
    threshold: float = 0.5,
    min_area: int = 0,
    morph_open: int = 0,
    morph_close: int = 0,
) -> None:
    """Process a single image."""
    # Load image
    image = load_image_grayscale(input_path)

    # Run tiled inference
    prob_map = inference(image)

    # Post-process
    binary_mask = postprocess(
        prob_map,
        threshold=threshold,
        min_area=min_area,
        morph_open=morph_open,
        morph_close=morph_close,
    )

    # Save output
    save_mask_png(binary_mask, output_path)


def main():
    args = parse_args()

    # Get device
    device = get_device(args.device)
    print(f"Using device: {device}")

    # Load checkpoint and extract config
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)

    # Get model config from checkpoint
    config = checkpoint.get("config", {})
    encoder_name = config.get("encoder_name", "resnet50")
    architecture = config.get("architecture", "unet")
    in_channels = config.get("in_channels", 1)

    print(f"Model: {architecture} with {encoder_name} encoder, {in_channels} input channels")

    # Create model
    model = create_model(
        encoder_name=encoder_name,
        in_channels=in_channels,
        architecture=architecture,
    )

    # Load weights
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model = model.to(device)
    model.eval()

    # Create inference engine
    inference = TiledInference(
        model=model,
        device=device,
        tile_size=args.tile_size,
        overlap=args.overlap,
        batch_tiles=args.batch_tiles,
        window_type=args.window_type,
        in_channels=in_channels,
    )

    # Determine input type (file or directory)
    input_path = Path(args.input)
    output_path = Path(args.output)

    if input_path.is_file():
        # Single file
        print(f"Processing: {input_path}")
        process_single_image(
            str(input_path),
            str(output_path),
            inference,
            threshold=args.threshold,
            min_area=args.min_area,
            morph_open=args.morph_open,
            morph_close=args.morph_close,
        )
        print(f"Saved to: {output_path}")

    elif input_path.is_dir():
        # Directory of images
        output_path.mkdir(parents=True, exist_ok=True)

        # Find all images
        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
        image_files = [
            f for f in input_path.iterdir()
            if f.suffix.lower() in image_extensions
        ]

        print(f"Found {len(image_files)} images")

        for img_file in tqdm(image_files, desc="Processing images"):
            out_file = output_path / f"{img_file.stem}.png"
            try:
                process_single_image(
                    str(img_file),
                    str(out_file),
                    inference,
                    threshold=args.threshold,
                    min_area=args.min_area,
                    morph_open=args.morph_open,
                    morph_close=args.morph_close,
                )
            except Exception as e:
                print(f"Error processing {img_file}: {e}")

        print(f"Saved {len(image_files)} outputs to: {output_path}")

    else:
        raise FileNotFoundError(f"Input not found: {input_path}")


if __name__ == "__main__":
    main()
