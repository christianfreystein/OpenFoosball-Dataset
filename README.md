# OpenFoosball-Dataset

A large-scale computer vision dataset and toolkit for **object detection** and **tracking** in the game of foosball (table soccer). The project provides annotated image datasets, YOLO-based training and inference pipelines, and an offline ball tracker — everything needed to detect balls, puppets, and playing fields in foosball footage and compute downstream statistics.

<!-- TODO: Embed or link demo videos here once hosted -->
<!-- Ball Tracking Demo: videos/SiMo_yolov11n_Slow_and_Fast_Ball_Detection_Tracked.mp4 -->
<!-- Playing Field + Detection Demo: videos/yolo_annotated_fullres_sidekick_harburg.mp4 -->
<!-- Puppet Detection Demo: placeholder -->

---

## Highlights

- **Three annotated sub-datasets** with **11,831+ labeled frames** from 9 diverse sources — covering balls (with speed/difficulty labels), puppets, and playing field areas. All labels follow a consistent [Labeling Guide](docs/Labeling%20Guide%20-En.pdf).
- **DatasetArchitect** pipeline to build clean, split, and cropped training sets from raw annotations
- **Ultralytics-based YOLO training configs** with tuned augmentation parameters ready to use
- **Inference pipelines** for images and videos with automatic playing field cropping
- **Offline single-object ball tracker** specialized for foosball match videos, with Kalman filter prediction and re-identification across occlusions

---

## Quick Start

### 1. Install

Tested on **Python 3.12**. Requires **PyTorch with CUDA** for training.

```bash
git clone https://github.com/<your-username>/OpenFoosball-Dataset.git
cd OpenFoosball-Dataset

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS

pip install torch torchvision  # install with CUDA support matching your system
pip install -r requirements.txt
```

**Key dependencies:** `ultralytics` · `supervision` · `opencv-python` · `albumentations` · `numpy` · `PyYAML` · `tqdm`

> See [docs/installation.md](docs/installation.md) for the full setup guide.

### 2. Get the Data

Download a ready-to-use processed dataset and place it under `data/processed/`. The dataset comes with `data.yaml` and pre-split train/val/test folders — no extra preparation needed.

<!-- TODO: Add download link for processed dataset -->

> **Advanced:** To build your own dataset from raw annotations, see the [Dataset Guide](docs/dataset-guide.md).

### 3. Train a Model

A tuned training config for ball detection is provided:

```bash
python scripts/train_yolo_object_detection.py --config configs/training/yolo26n_slow_and_fast_ball_detection.yaml
```

> Adjust `data` and `model` paths in the YAML file to match your local setup. See [docs/training.md](docs/training.md) for details.

### 4. Run Inference

**On a video:**

```bash
python scripts/run_yolo_video_inference.py --config configs/inference/yolo_video.yaml
```

**On an image folder:**

```bash
python scripts/run_yolo_images_inference.py --config configs/inference/yolo_images.yaml
```

Both produce annotated outputs with bounding boxes and optional playing field cropping. See [docs/inference.md](docs/inference.md).

### 5. Track the Ball

After video inference with `json_output_path` set, run the offline tracker:

```bash
python scripts/run_offline_tracking_visualization.py --config configs/tracking/offline_tracking.yaml
```

Produces a video with color-coded tracks, trail lines, and a tracked JSON for downstream analysis. See [docs/tracking.md](docs/tracking.md).

---

## Repository Structure

```
OpenFoosball-Dataset/
├── configs/
│   ├── dataset/           # DatasetArchitect recipe YAMLs
│   ├── inference/         # YOLO inference configs (images & video)
│   ├── tracking/          # Offline tracking configs
│   └── training/          # YOLO training configs with augmentations
├── data/                  # Datasets (gitignored)
│   ├── raw/               # Raw annotated datasets
│   └── processed/         # Built training datasets (train/val/test splits)
├── docs/                  # Detailed guides and reference documents
├── foosball/              # Core Python package
│   ├── annotations/       # YOLO label and JSON I/O
│   ├── dataset/           # DatasetArchitect (audit, selection, geometry, export)
│   ├── detection/         # Ultralytics YOLO detector wrapper
│   ├── io/                # Video I/O utilities
│   ├── pipelines/         # Inference pipelines (images & video)
│   ├── preprocessing/     # Cropping (fixed margin, playing field YOLO)
│   ├── tracking/          # Offline ball tracker with Kalman filter
│   └── config_utils.py    # YAML → dataclass config loader
├── scripts/               # Entry-point scripts
│   ├── download_raw_dataset.py
│   ├── run_dataset_architect.py
│   ├── run_yolo_images_inference.py
│   ├── run_yolo_video_inference.py
│   ├── run_offline_tracking_visualization.py
│   ├── train_yolo_object_detection.py
│   └── visualize_annotations.py
├── weights/               # Model weight files (gitignored)
├── videos/                # Demo videos
├── requirements.txt
├── CHANGELOG.md
└── LICENSE
```

---

## Guides

| Guide | Description |
|---|---|
| [Installation](docs/installation.md) | Full setup: Python, PyTorch, CUDA, dependencies |
| [Dataset Guide](docs/dataset-guide.md) | Raw data structure, DatasetArchitect pipeline, building custom datasets |
| [Training](docs/training.md) | Training YOLO models, config anatomy, augmentations |
| [Inference](docs/inference.md) | Running detection on images and videos, crop modes |
| [Tracking](docs/tracking.md) | Offline ball tracking, Kalman filter parameters, output format |

### Reference Documents

- [Labeling Guide](docs/Labeling%20Guide%20-En.pdf) — Annotation conventions and class definitions
- [Foosball Statistics Tool](docs/2025_02_05_Christian_Freystein_Foosball_Statistics_Tool.pdf) — Project presentation and motivation

---

## Motivation

Foosball is a fast-paced game where the ball can move at extreme speeds and players (puppets) swap positions in fractions of a second. Reliable computer vision in this domain enables automated match analysis — tracking ball possession, counting goals, measuring shot speed, and generating player statistics. This project lowers the barrier to entry by providing high-quality labeled data, proven training recipes, and an end-to-end pipeline from raw video to tracked ball trajectories.

## What's Next

- Public release of pre-built processed datasets for direct download
- Pretrained model weights for ball, puppet, and playing field detection
- Baseline performance table with metrics across models and datasets
- Additional annotated data to grow the dataset
- Synthetic data generation (from a companion project)
- More model architectures and training recipes

---

## Contributors

This project would not be possible without the generous contributions of data, footage, and expertise from the foosball community:

**Gudejo** · **Tom** · **Youho** · **Lars & Elias (TischKickTV)** · **Chris** · **Melike** · **Nikolai** · **KickerTech** · **SEP-CM2-5**

---

## License

<!-- TODO: Choose Apache 2.0 or MIT and add LICENSE file content -->
See [LICENSE](LICENSE) for details.

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for version history and planned features.
