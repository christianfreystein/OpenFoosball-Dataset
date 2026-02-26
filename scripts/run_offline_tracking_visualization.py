from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from foosball.config_utils import load_dataclass_from_yaml
from foosball.tracking.visualize_tracking import TrackingVisualizationConfig, visualize_foosball_tracking

DEFAULT_CONFIG = str(Path(__file__).resolve().parents[1] / "configs" / "tracking" / "offline_tracking_input_video.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize offline ball tracking on a video.")
    parser.add_argument("-c", "--config", type=str, default=DEFAULT_CONFIG,
                        help=f"Path to config YAML. Default: {DEFAULT_CONFIG}")
    args = parser.parse_args()

    cfg = load_dataclass_from_yaml(args.config, TrackingVisualizationConfig)
    visualize_foosball_tracking(cfg)


if __name__ == "__main__":
    main()
