from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from foosball.config_utils import load_dataclass_from_yaml
from foosball.pipelines.infer_images_yolo import YoloImageFolderInferenceConfig, run_yolo_image_folder_inference

DEFAULT_CONFIG = str(Path(__file__).resolve().parents[1] / "configs" / "inference" / "yolo_images.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLO object detection on an image folder.")
    parser.add_argument("-c", "--config", type=str, default=DEFAULT_CONFIG,
                        help=f"Path to config YAML. Default: {DEFAULT_CONFIG}")
    args = parser.parse_args()

    cfg = load_dataclass_from_yaml(args.config, YoloImageFolderInferenceConfig)
    run_yolo_image_folder_inference(cfg)


if __name__ == "__main__":
    main()
