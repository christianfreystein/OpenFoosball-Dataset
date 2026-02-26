from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import supervision as sv


def _xyxy_to_normalized_xywh(xyxy: np.ndarray, *, frame_w: int, frame_h: int) -> list[float]:
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    x_center = x1 + w / 2.0
    y_center = y1 + h / 2.0
    return [x_center / frame_w, y_center / frame_h, w / frame_w, h / frame_h]


def detections_to_foosball_boxes(detections: sv.Detections, *, frame_w: int, frame_h: int) -> list[dict[str, Any]]:
    if detections.xyxy is None or len(detections) == 0:
        return []

    boxes: list[dict[str, Any]] = []
    for xyxy, conf, cls in zip(detections.xyxy, detections.confidence, detections.class_id):
        boxes.append(
            {
                "bbox": _xyxy_to_normalized_xywh(xyxy, frame_w=frame_w, frame_h=frame_h),
                "conf": float(conf) if conf is not None else 0.0,
                "cls": int(cls) if cls is not None else 0,
            }
        )
    return boxes


@dataclass
class FoosballJsonWriter:
    output_path: str

    def __post_init__(self) -> None:
        self._frames: list[dict[str, Any]] = []

    def add_frame(
        self,
        *,
        frame_index: int,
        detections: sv.Detections,
        frame_w: int,
        frame_h: int,
        inference_speed: Optional[dict[str, Any]] = None,
    ) -> None:
        frame_data: dict[str, Any] = {
            "frame_count": int(frame_index),
            "boxes": detections_to_foosball_boxes(detections, frame_w=frame_w, frame_h=frame_h),
        }
        if inference_speed is not None:
            frame_data["inference_speed"] = inference_speed

        self._frames.append(frame_data)

    def save(self) -> None:
        path = Path(self.output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self._frames, f, indent=4)


def load_foosball_json(path: str) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
