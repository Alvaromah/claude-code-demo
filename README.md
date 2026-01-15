# Braille Document Segmentation

A production-ready semantic segmentation model for digitizing braille documents. Converts noisy photos of braille paper (with shadows, wrinkles, stains, and handwritten notes) into clean binary images with white backgrounds and black braille dots only.

## Features

- **Patch-based training** from 2048x2048 full pages (no pre-cropping required)
- **Positive sampling** to avoid empty patches and stabilize training
- **Sliding-window inference** with weighted blending for seamless output
- **AMP support** for fast GPU training
- **CPU debugging mode** for quick iteration
- **Weights & Biases logging** for experiment tracking
- **Configurable encoder** via CLI (ResNet, EfficientNet, etc.)

## Project Structure

```
braille-segmentation/
├── src/
│   ├── __init__.py
│   ├── dataset.py      # Data loading, patch extraction, augmentations
│   ├── model.py        # SMP model factory
│   ├── losses.py       # BCE + Dice combined loss
│   ├── metrics.py      # Dice, IoU, precision, recall
│   ├── train.py        # Training script
│   ├── inference.py    # Tiled inference with stitching
│   ├── utils.py        # Utilities (seeding, I/O, tiling)
│   └── visualize.py    # Data inspection tool
├── data/
│   ├── train/
│   │   ├── images/     # 2048x2048 training images
│   │   └── masks/      # 2048x2048 masks (JPG, same filename)
│   └── val/
│       ├── images/
│       └── masks/
├── checkpoints/        # Model checkpoints
├── outputs/            # Inference outputs
├── requirements.txt
└── README.md
```

## Installation

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

## Data Preparation

### Image Requirements
- **Full page images**: 2048x2048 pixels (JPG or PNG)
- **Grayscale or RGB**: Both supported (converted to grayscale internally)

### Mask Requirements (CRITICAL)
- **Format**: JPG (can also use PNG)
- **Size**: Must match image size (2048x2048)
- **Naming**: Same base filename as corresponding image
- **Content**: Black dots (foreground), white background

**Important**: JPG masks may not be perfectly binary (compression artifacts). The code automatically binarizes masks using:
- **Default**: Otsu's threshold (recommended for most cases)
- **Optional**: Fixed threshold via `--mask_threshold` (for reproducibility)

### Directory Structure
```
data/
├── train/
│   ├── images/
│   │   ├── page_001.jpg
│   │   ├── page_002.jpg
│   │   └── ...
│   └── masks/
│       ├── page_001.jpg    # Same name as image
│       ├── page_002.jpg
│       └── ...
└── val/
    ├── images/
    └── masks/
```

### Verifying Data

Inspect your data before training:

```bash
# Visualize mask binarization and patches
python -m src.visualize \
    --data_dir data/train \
    --output_dir outputs/visualizations \
    --show_augmented

# Log to wandb for remote inspection
python -m src.visualize \
    --data_dir data/train \
    --wandb_project braille-segmentation
```

## Training

### Quick Start (GPU)

```bash
python -m src.train \
    --train_dir data/train \
    --val_dir data/val \
    --epochs 100 \
    --batch_size 1 \
    --patch_size 768 \
    --encoder_name resnet50 \
    --wandb_project braille-segmentation
```

### Fast Debug Run (CPU)

Test your setup with a quick iteration:

```bash
python -m src.train \
    --train_dir data/train \
    --val_dir data/val \
    --device cpu \
    --fast_dev_run \
    --num_workers 0
```

### Full Training Options

```bash
python -m src.train \
    --train_dir data/train \
    --val_dir data/val \
    --out_dir checkpoints \
    --epochs 100 \
    --batch_size 1 \
    --lr 1e-4 \
    --patch_size 768 \
    --num_workers 4 \
    --encoder_name resnet50 \
    --architecture unet \
    --device auto \
    --seed 42 \
    --pos_patch_prob 0.8 \
    --min_pos_pixels 100 \
    --max_patch_tries 10 \
    --wandb_project braille-segmentation \
    --wandb_run_name experiment_01
```

### CLI Arguments Reference

| Argument | Default | Description |
|----------|---------|-------------|
| `--train_dir` | `data/train` | Training data directory |
| `--val_dir` | `data/val` | Validation data directory |
| `--out_dir` | `checkpoints` | Output directory for checkpoints |
| `--epochs` | `100` | Number of training epochs |
| `--batch_size` | `1` | Batch size (1 recommended for 768 patches) |
| `--lr` | `1e-4` | Learning rate |
| `--patch_size` | `768` | Patch size (512 or 768) |
| `--encoder_name` | `resnet50` | Encoder backbone |
| `--device` | `auto` | Device: auto, cpu, or cuda |
| `--fast_dev_run` | `False` | Quick debug mode (10 train + 2 val batches) |
| `--pos_patch_prob` | `0.8` | Probability of positive sampling |
| `--min_pos_pixels` | `100` | Minimum positive pixels per patch |
| `--mask_threshold` | `None` | Fixed mask threshold (None=Otsu) |
| `--grad_accum_steps` | `1` | Gradient accumulation steps |

### Encoder Options

The `--encoder_name` argument accepts any encoder supported by [segmentation_models_pytorch](https://github.com/qubvel/segmentation_models.pytorch):

- **ResNet**: `resnet34`, `resnet50`, `resnet101`
- **EfficientNet**: `efficientnet-b0` through `efficientnet-b7`
- **ResNeXt**: `resnext50_32x4d`, `resnext101_32x8d`
- **DenseNet**: `densenet121`, `densenet169`
- **And many more** (see SMP documentation)

## Inference

### Single Image

```bash
python -m src.inference \
    --checkpoint checkpoints/best_model.pth \
    --input path/to/image.jpg \
    --output output.png
```

### Directory of Images

```bash
python -m src.inference \
    --checkpoint checkpoints/best_model.pth \
    --input path/to/images/ \
    --output path/to/outputs/
```

### Full Inference Options

```bash
python -m src.inference \
    --checkpoint checkpoints/best_model.pth \
    --input input.jpg \
    --output output.png \
    --tile_size 768 \
    --overlap 0.25 \
    --batch_tiles 4 \
    --threshold 0.5 \
    --min_area 10 \
    --morph_open 0 \
    --morph_close 0 \
    --window_type hann \
    --device auto
```

### Inference CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--checkpoint` | Required | Path to model checkpoint |
| `--input` | Required | Input image or directory |
| `--output` | Required | Output path or directory |
| `--tile_size` | `768` | Tile size for inference |
| `--overlap` | `0.25` | Overlap fraction (0-1) |
| `--batch_tiles` | `4` | Tiles processed in parallel |
| `--threshold` | `0.5` | Probability threshold |
| `--min_area` | `0` | Remove components smaller than this |
| `--morph_open` | `0` | Morphological opening kernel size |
| `--morph_close` | `0` | Morphological closing kernel size |
| `--window_type` | `hann` | Blending window: hann, gaussian, uniform |

## Troubleshooting

### Visible Seams in Output

If you see tile boundaries in inference output:
1. **Increase overlap**: `--overlap 0.3` or `--overlap 0.4`
2. **Use Hann/Gaussian window**: `--window_type hann` (default)
3. **Check model quality**: Poor training can cause inconsistent predictions

### Poor Segmentation Quality

1. **Check mask binarization**: Run `visualize.py` to verify masks look correct
2. **Adjust threshold**: Try `--mask_threshold 128` for fixed threshold
3. **Check positive sampling**: Ensure `--pos_patch_prob 0.8` and `--min_pos_pixels 100`
4. **Train longer**: Dice > 0.8 typically requires 50+ epochs

### Class Imbalance Issues

Braille dots are typically sparse (< 5% of pixels). The combined BCE + Dice loss handles this, but if you see all-background predictions:
1. **Increase positive sampling**: `--pos_patch_prob 0.9`
2. **Lower min_pos_pixels**: `--min_pos_pixels 50`
3. **Check data quality**: Ensure masks actually have foreground pixels

### Out of Memory (GPU)

1. **Use batch_size=1** (default, recommended for 768 patches)
2. **Try patch_size=512**: Reduces memory ~56%
3. **Use gradient accumulation**: `--grad_accum_steps 4` simulates larger batch
4. **Reduce batch_tiles during inference**: `--batch_tiles 2`

### Slow Training

1. **Enable GPU**: `--device cuda`
2. **Increase workers**: `--num_workers 8` (but not more than CPU cores)
3. **Use smaller encoder**: `resnet34` instead of `resnet50`

### CPU Debugging Tips

For fast iteration on CPU:
```bash
python -m src.train \
    --device cpu \
    --fast_dev_run \
    --num_workers 0 \
    --batch_size 1
```

This runs 10 training + 2 validation batches and exits.

## Model Architecture

### Default Configuration
- **Architecture**: U-Net with skip connections
- **Encoder**: ResNet50 (ImageNet pretrained)
- **Input**: 1-channel grayscale (768x768 patches)
- **Output**: 1-channel logits (apply sigmoid for probabilities)

### Why U-Net?
U-Net's encoder-decoder structure with skip connections preserves fine spatial details like braille dots. The skip connections ensure dot locations are not lost during downsampling.

### Grayscale Input
We use true 1-channel input (`in_channels=1`) for efficiency. SMP adapts the pretrained encoder's first layer by averaging/summing RGB weights. This works well for most encoders. If you observe training issues, try `--in_channels 3` (grayscale replicated to 3 channels).

## Experiment Tracking

All metrics are logged to Weights & Biases:

- **Training**: loss, dice, iou, precision, recall
- **Validation**: loss, dice, iou, precision, recall
- **Learning rate** schedule
- **Sample predictions** (every 5 epochs)

View your experiments at: https://wandb.ai/your-username/braille-segmentation

## License

This project is provided as-is for research and educational purposes.
