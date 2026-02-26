# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0] - 2026-02-26

First public release of the OpenFoosball-Dataset repository.

### Dataset
- **11,831 labeled frames** for ball detection from 9 diverse sources (tournaments, private setups, high-speed footage, hard cases).
- Three sub-datasets: **Balls** (slow/fast with difficulty labels), **Puppets** (ball, puppet, adjusting ring), **Playing Field** (field area bounding box).
- All labels manually reviewed and adjusted for consistency following the Labeling Guide.
- YOLO-format annotations (normalized bounding boxes) with mirrored image/label folder structure.

### Core Package (`foosball/`)
- `annotations/` — YOLO label file and JSON detection I/O.
- `dataset/` — **DatasetArchitect** pipeline: audit, selection, geometry, and export stages for building curated training datasets from raw annotations.
- `detection/` — Ultralytics YOLO detector wrapper.
- `io/` — Video writer with codec fallback support.
- `pipelines/` — YOLO inference pipelines for image folders and video files with dataclass-based configuration.
- `preprocessing/` — Image cropping: fixed-margin and YOLO-based playing field cropping.
- `tracking/` — Offline single-object ball tracker with Kalman filter prediction and re-identification heuristics.
- `visualization/` — Detection and tracking visualization utilities.
- `config_utils.py` — Generic YAML-to-dataclass configuration loader.

### Scripts
- `train_yolo_object_detection.py` — Train YOLO models using Ultralytics with YAML configs.
- `run_yolo_video_inference.py` — Run object detection on video files.
- `run_yolo_images_inference.py` — Run object detection on image folders.
- `run_offline_tracking_visualization.py` — Run offline ball tracking and produce annotated video output.
- `run_dataset_architect.py` — Build processed datasets from raw data using recipe YAMLs.
- `visualize_annotations.py` — Visualize ground-truth YOLO bounding box annotations on images.
- `download_raw_dataset.py` — Download raw dataset archives from Google Drive with auto-extraction.

### Configurations
- **Dataset recipes:** Balls, Puppets, Playing Field — with class remapping, split ratios, crop methods, and sampling rules.
- **Training configs:** YOLOv26n ball detection, YOLOv11n playing field detection, YOLOv11n puppet detection — with tuned augmentation parameters.
- **Inference configs:** YOLO image and video inference with playing field cropping options.
- **Tracking configs:** Offline tracking with Kalman filter parameters tuned for different video resolutions.

### Documentation
- `README.md` — Project overview, quick start guide, repository structure, and guide index.
- `docs/installation.md` — Full setup instructions (Python, PyTorch, dependencies).
- `docs/dataset-guide.md` — Raw data structure, data source table, DatasetArchitect pipeline tutorial.
- `docs/training.md` — YOLO training workflow with config anatomy and tips.
- `docs/inference.md` — Image and video inference with crop mode explanations.
- `docs/tracking.md` — Offline ball tracking pipeline, parameter reference, output format.
- Labeling Guide (PDF) and Foosball Statistics Tool presentation (PDF).
- `requirements.txt` with key dependencies.

### Infrastructure
- Project structure: `foosball/` package at root, `scripts/`, `configs/`, `data/`, `weights/`, `docs/`, `videos/`.
- `.gitignore` to keep model weights and dataset files out of version control.