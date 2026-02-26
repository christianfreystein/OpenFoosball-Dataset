# Dataset Guide (Advanced)

This guide explains how the raw datasets are structured and how to build your own curated training datasets using the **DatasetArchitect** pipeline. If you just want to train a model on the pre-built datasets, see the [Training Guide](training.md) instead.

---

## Raw Data Structure

Raw datasets live under `data/raw/` and follow this layout:

```
data/raw/<DatasetName>/
├── images/
│   ├── Subfolder_A/
│   │   ├── frame_0001.jpg
│   │   ├── frame_0002.jpg
│   │   └── ...
│   └── Subfolder_B/
│       └── ...
├── labels/
│   ├── Subfolder_A/
│   │   ├── frame_0001.txt
│   │   └── ...
│   └── Subfolder_B/
│       └── ...
└── obj.names          # class name list (one per line)
```

- **images/** and **labels/** mirror each other — every image has a corresponding `.txt` label file with the same stem.
- Labels use the **YOLO format**: `<class_id> <x_center> <y_center> <width> <height>` (normalized 0–1).
- `obj.names` lists the original class names, one per line, indexed from 0.

### Data Sources

The ball detection raw dataset (**OpenFoosball-Balls-Raw**) comprises **11,831 frames** from 9 distinct sources. All labels have been manually reviewed and adjusted to follow a consistent [Labeling Guide](Labeling%20Guide%20-En.pdf).

| Folder | Frames | Source | Significance |
|---|---|---|---|
| TischKickTV_Leonhart_Highlights | 2,979 | Provided by TischKickTV | Tournament variety: local tournament recordings from Bonn, Braunschweig, and Hamburg |
| Topview_Leonhart_Private_Setup | 2,836 | SEP-CM2-5 (Roboflow) | High volume: massive single-setup top-view dataset from a private environment |
| High_Diversity_Collection | 1,684 | Scraped by Gudejo; adjusted | The backbone: baseline diversity to prevent overfitting; lacks rare high-speed cases |
| Dynamic_Angle_Tornado_Bonzini | 1,236 | Provided by Tom; adjusted | Unique "flying" camera: rare footage with high variety in perspectives from a moving camera |
| Fast_Motion_Streak | 1,022 | Collected and labeled (18 sources) | High-speed tracking: almost exclusively "streak" frames, essential for high-velocity ball tracking |
| Hard_Cases_Collection | 1,000 | Curated via failure analysis | Failure mitigation: specifically targets occlusions where standard models fail |
| Singles_Final_Garlando_Leonhart | 445 | Provided by Tom | Tournament men's final: fixed-perspective footage on two table types (Garlando / Leonhart) |
| Kixx_Leonhart_Match | 350 | KickerTech | Club setting: standard Leonhart frames from the Kixx club in Hamburg |
| Topview_Leonhart_Championship | 279 | Provided by Youho | "Laboratory" conditions: high-quality video, perfect lighting, no motion blur |
| **Total** | **11,831** | | |

### Three Sub-Datasets

| Dataset | Classes | Description |
|---|---|---|
| **OpenFoosball-Balls-Raw** | Ball (slow, easy/moderate/hard), Ball (fast), Ball (unclear/impossible) | Ball detection with difficulty and speed labels |
| **OpenFoosball-Puppets-Raw** | Ball, Puppet, Adjusting Ring | Puppet and ball detection on the playing field |
| **OpenFoosball-Playing-Field-Raw** | Playing Field | Playing field area bounding box detection |

## Downloading Raw Data

Use the download script to fetch raw data from Google Drive:

```bash
python scripts/download_raw_dataset.py --file-id <GOOGLE_DRIVE_FILE_ID>
```

The file is downloaded into `data/raw/` and automatically extracted if it is a zip archive. Use `--no-extract` to skip extraction.

## DatasetArchitect

The DatasetArchitect takes a raw dataset and produces a clean, split, and optionally cropped training dataset in a single pipeline. It runs in four stages:

1. **Audit** — Scans the raw dataset, counts images/labels per folder, detects missing labels, excluded classes, and empty labels.
2. **Selection** — Samples frames from each folder according to the recipe (random, strided, or class-balanced sampling). Splits into train/val/test.
3. **Geometry** — Crops images (fixed margin or YOLO-based playing field detection), resizes to the target size, and remaps bounding box coordinates.
4. **Export** — Writes the final dataset structure with `data.yaml`, `obj.names`, split text files, and a copy of the recipe.

### Recipe YAML

Each dataset build is controlled by a recipe YAML file in `configs/dataset/`. Here is an annotated example:

```yaml
# Project metadata
project_name: "OpenFoosball-Balls"
seed: 42
target_size: [640, 640]

# Input / output directories
input_dir: "data/raw/OpenFoosball-Balls-Raw"
output_dir: "data/processed/OpenFoosball-Balls"

# Train / val / test split ratios
split_file: null                # set to a path to reuse an existing split.json
split_ratios:
  train: 0.7
  val: 0.2
  test: 0.1

# Original class IDs from the raw dataset
original_classes:
  0: "Ball (slow, easy)"
  1: "Ball (slow, moderate)"
  # ...

# New (simplified) classes for the output dataset
new_classes:
  0: "Ball"
  1: "Ball_Fast"

# Mapping: original class ID → new class ID
class_mapping:
  0: 0
  1: 0
  3: 1
  4: 1

# Classes to discard entirely
exclude_classes: [5, 6]

# Background (negative) samples
background:
  count: 5
  method: "class-balanced"      # "random", "strided", or "class-balanced"

# Crop method
crop:
  method: "playing_field_yolo"  # "playing_field_yolo", "fixed_margin", or "none"
  playing_field_model_path: "weights/yolo11n_playing_field_area.pt"
  playing_field_class_id: 0
  playing_field_confidence: 0.75
  playing_field_tolerance: 0.20
  playing_field_make_square: true
  fixed_margin: [0.05, 0.05, 0.15, 0.15]  # only used with "fixed_margin"

# Per-folder sampling rules (folders not listed default to "all" with method "random")
sampling:
  Hard_Cases_Collection:
    count: 20
    method: "random"
  Fast_Motion_Streak:
    count: 20
    method: "random"
```

### Running the DatasetArchitect

**Dry run** (audit only, no files written):

```bash
python scripts/run_dataset_architect.py -c configs/dataset/Balls-Dataset.yaml --dry-run
```

**Full run:**

```bash
python scripts/run_dataset_architect.py -c configs/dataset/Balls-Dataset.yaml
```

### Output Structure

```
data/processed/<ProjectName>/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
├── data.yaml          # Ultralytics YOLO dataset config
├── obj.names          # New class names
├── obj.data           # Legacy config file
├── split.json         # Reproducible split record
├── recipe.yaml        # Copy of the input recipe
├── report.txt         # Audit and selection report
├── train.txt
├── val.txt
└── test.txt
```

The `data.yaml` file is what you pass to Ultralytics YOLO for training (see [Training Guide](training.md)).

## Visualizing Ground-Truth Annotations

After building a dataset (or on raw data), you can visualize the bounding box annotations overlaid on the images:

```bash
python scripts/visualize_annotations.py --base-dir data/processed/<ProjectName> --split train --output-dir output/visualized_annotations
```

The script finds matching image–label pairs, draws color-coded bounding boxes with class names, and saves the annotated images. If an `obj.names` file is present, it uses those class names for the labels.
