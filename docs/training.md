# Training Guide

This guide walks you through training a YOLO object detection model on the OpenFoosball datasets using [Ultralytics](https://docs.ultralytics.com/).

---

## Prerequisites

- A processed dataset with a `data.yaml` file (see [Dataset Guide](dataset-guide.md) for building your own, or download a ready-to-use dataset)
- A base model weight file (`.pt`) — e.g. a pretrained YOLOv11n or YOLOv26n checkpoint
- PyTorch with CUDA installed (see [Installation](installation.md))

## Training Configuration

Training is controlled by a YAML config file. Ready-to-use configs are provided in `configs/training/`.

**Example — Ball Detection** (`configs/training/yolo26n_slow_and_fast_ball_detection.yaml`):

```yaml
mode: train
data: data/processed/OpenFoosball-Balls/data.yaml
model: weights/yolov26n_40_epochs.pt
imgsz: 640
batch: -1          # auto-select batch size based on GPU memory
fraction: 1.0
epochs: 75

# Augmentation parameters
hsv_h: 0.0075
hsv_s: 0.7
hsv_v: 0.4
translate: 0.05
scale: 0.1
fliplr: 0.5
mosaic: 0.5
erasing: 0.0
auto_augment: 'randaugment'
degrees: 2.0
shear: 3.0
perspective: 0.00005
flipud: 0.0
bgr: 0.0
mixup: 0.0
cutmix: 0.0
```

### Key Parameters

| Parameter | Description |
|---|---|
| `data` | Path to the dataset's `data.yaml` file |
| `model` | Path to a pretrained `.pt` weight file |
| `imgsz` | Input image size (640 is standard) |
| `batch` | Batch size (`-1` = auto based on GPU memory) |
| `epochs` | Number of training epochs |
| `mosaic` | Mosaic augmentation strength (0.0–1.0) |

> **Note:** The provided config files may contain absolute paths. Adjust the `data` and `model` paths to match your local setup.

## Running Training

```bash
python scripts/train_yolo_object_detection.py --config configs/training/yolo26n_slow_and_fast_ball_detection.yaml
```

The script loads the YAML config, initializes the YOLO model, and starts training. Progress is displayed in the terminal by Ultralytics.

## Training Output

Ultralytics saves all training artifacts to the `runs/detect/train*/` directory:

- `weights/best.pt` — best model checkpoint (by validation mAP)
- `weights/last.pt` — last epoch checkpoint
- `results.csv` — per-epoch metrics
- Confusion matrices, PR curves, and sample predictions

Copy the best checkpoint (e.g. `runs/detect/train/weights/best.pt`) into `weights/` for use in inference and tracking.

## Other Datasets

The same workflow applies to the **Playing Field** and **Puppets** datasets — only the config file changes:

| Dataset | Config |
|---|---|
| Ball Detection | `configs/training/yolo26n_slow_and_fast_ball_detection.yaml` |
| Playing Field | `configs/training/yolov11n_playing_field_bounding_box_640.yaml` |
| Puppets | `configs/training/yolov11n_high_quality_puppets_data_640_playing_field_cropped.yaml` |

Each config uses the same structure and can be customized by adjusting paths, epochs, and augmentation parameters.

## Tips

- **`batch: -1`** lets Ultralytics auto-select the largest batch size that fits in GPU memory.
- **Augmentation defaults** in the provided configs are tuned for foosball data. For small objects (balls), lower `mosaic` and `scale` values help preserve detail.
- **Resume training** by pointing `model` to a `last.pt` checkpoint and adding `resume: true` to the config.
