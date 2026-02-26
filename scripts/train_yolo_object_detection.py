from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultralytics import YOLO

DEFAULT_CONFIG = str(
    Path(__file__).resolve().parents[1]
    / "configs"
    / "training"
    / "yolov11n_Slow_and_Fast_Ball_Detection_Dataset_2025_cropped_playing_field_0_1_ultralytics.yaml"
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a YOLO object detection model.")
    parser.add_argument("-c", "--config", type=str, default=DEFAULT_CONFIG,
                        help=f"Path to Ultralytics training config YAML. Default: {DEFAULT_CONFIG}")
    args = parser.parse_args()

    cfg_path = args.config
    print(f"Training config: {cfg_path}")

    import yaml
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_path = cfg.get("model")
    if not model_path:
        raise ValueError("Training config must contain a 'model' key pointing to a .pt or model YAML file.")

    print(f"Loading model from: {model_path}")
    model = YOLO(model_path)
    model.train(cfg=cfg_path)


if __name__ == "__main__":
    main()
