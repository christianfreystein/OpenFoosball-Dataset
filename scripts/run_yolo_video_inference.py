from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from foosball.config_utils import load_dataclass_from_yaml
from foosball.pipelines.infer_video_yolo import YoloVideoInferenceConfig, run_yolo_video_inference

DEFAULT_CONFIG = str(Path(__file__).resolve().parents[1] / "configs" / "inference" / "yolo_video.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YOLO object detection on a video file.")
    parser.add_argument("-c", "--config", type=str, default=DEFAULT_CONFIG,
                        help=f"Path to config YAML. Default: {DEFAULT_CONFIG}")
    args = parser.parse_args()

    cfg = load_dataclass_from_yaml(args.config, YoloVideoInferenceConfig)
    run_yolo_video_inference(cfg)


if __name__ == "__main__":
    main()
