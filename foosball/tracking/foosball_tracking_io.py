from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def save_tracked_data_to_json(tracked_results_by_frame, output_json_path: str, frame_width: int, frame_height: int) -> None:
    json_output_data: list[dict[str, Any]] = []

    for frame_idx in sorted(tracked_results_by_frame.keys()):
        frame_data: dict[str, Any] = {
            "frame_count": int(frame_idx),
            "boxes": [],
            "current_ball_location": None,
            "ball_status": "Unknown",
        }

        best_ball_confidence = -1.0
        best_ball_bbox = None
        best_ball_cls = None

        for det, track_id in tracked_results_by_frame[frame_idx]:
            x_min, y_min, x_max, y_max = det.bbox

            width = (x_max - x_min) / frame_width
            height = (y_max - y_min) / frame_height
            x_center = (x_min + x_max) / 2 / frame_width
            y_center = (y_min + y_max) / 2 / frame_height

            box_entry = {
                "bbox": [x_center, y_center, width, height],
                "conf": float(det.confidence),
                "cls": int(getattr(det, "cls", 0)),
                "id": int(track_id),
            }
            frame_data["boxes"].append(box_entry)

            cls_id = box_entry["cls"]
            if best_ball_bbox is None:
                best_ball_confidence = det.confidence
                best_ball_bbox = box_entry["bbox"]
                best_ball_cls = cls_id
            else:
                if best_ball_cls != 0 and cls_id == 0:
                    best_ball_confidence = det.confidence
                    best_ball_bbox = box_entry["bbox"]
                    best_ball_cls = cls_id
                elif best_ball_cls == cls_id and det.confidence > best_ball_confidence:
                    best_ball_confidence = det.confidence
                    best_ball_bbox = box_entry["bbox"]

        if best_ball_bbox:
            frame_data["current_ball_location"] = best_ball_bbox

        json_output_data.append(frame_data)

    path = Path(output_json_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(json_output_data, f, indent=4)
