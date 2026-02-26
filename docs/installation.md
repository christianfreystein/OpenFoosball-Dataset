# Installation

## Prerequisites

- **Python 3.12** (tested version; 3.10+ should work)
- **Git**
- **PyTorch with CUDA** (required for training, strongly recommended for inference)

## Setup

1. **Clone the repository**

```bash
git clone https://github.com/<your-username>/OpenFoosball-Dataset.git
cd OpenFoosball-Dataset
```

2. **Create a virtual environment**

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

3. **Install PyTorch** (match your CUDA version)

```bash
pip install torch torchvision
```

> Make sure to install a PyTorch build that matches your CUDA version. CPU-only builds work for inference but training requires GPU support.

4. **Install project dependencies**

```bash
pip install -r requirements.txt
```

## Dependencies

| Package | Purpose |
|---|---|
| `ultralytics` | YOLO model training and inference |
| `supervision` | Detection post-processing and visualization |
| `opencv-python` | Image and video I/O |
| `albumentations` | Image augmentations during dataset building |
| `numpy` | Numerical operations |
| `PyYAML` | Configuration file parsing |
| `tqdm` | Progress bars |

## Verify Installation

```python
from ultralytics import YOLO
import supervision as sv
import cv2
import albumentations as A

print("All dependencies installed successfully.")
```
