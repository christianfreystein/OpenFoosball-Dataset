from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import json
from tqdm import tqdm

from .foosball_tracking_io import save_tracked_data_to_json
from .offline_tracker_v2 import OfflineFoosballTrackerV2


@dataclass
class TrackingVisualizationConfig:
    input_video_path: str
    detection_json_path: str
    output_video_path: str
    output_tracked_json_path: Optional[str]
    trail_length_frames: int
    tracker_params: dict


def visualize_foosball_tracking(cfg: TrackingVisualizationConfig) -> None:
    with open(cfg.detection_json_path, "r", encoding="utf-8") as f:
        raw_detections_data = json.load(f)

    cap = cv2.VideoCapture(cfg.input_video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video file: {cfg.input_video_path}")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    all_detections_by_frame: dict[int, list[dict]] = {}
    for frame_data in raw_detections_data:
        frame_idx = int(frame_data["frame_count"])
        current_frame_detections: list[dict] = []
        for box_data in frame_data["boxes"]:
            cls_id = int(box_data["cls"])
            if cls_id not in (0, 1):
                continue

            x_center, y_center, width, height = box_data["bbox"]

            x_min = int((x_center - width / 2) * frame_width)
            y_min = int((y_center - height / 2) * frame_height)
            x_max = int((x_center + width / 2) * frame_width)
            y_max = int((y_center + height / 2) * frame_height)

            x_min = max(0, x_min)
            y_min = max(0, y_min)
            x_max = min(frame_width, x_max)
            y_max = min(frame_height, y_max)

            current_frame_detections.append(
                {"bbox": [x_min, y_min, x_max, y_max], "confidence": box_data["conf"], "cls": cls_id}
            )
        all_detections_by_frame[frame_idx] = current_frame_detections

    tracker = OfflineFoosballTrackerV2(**cfg.tracker_params)
    tracked_results_by_frame = tracker.process_video(all_detections_by_frame)

    if cfg.output_tracked_json_path:
        save_tracked_data_to_json(tracked_results_by_frame, cfg.output_tracked_json_path, frame_width, frame_height)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(cfg.output_video_path, fourcc, fps, (frame_width, frame_height))
    if not out.isOpened():
        raise IOError(f"Could not open video writer for: {cfg.output_video_path}")

    track_color_palette = [
        (0, 255, 0),
        (255, 0, 0),
        (0, 0, 255),
        (0, 255, 255),
        (255, 255, 0),
        (255, 0, 255),
        (128, 0, 128),
        (0, 128, 128),
        (128, 128, 0),
        (0, 165, 255),
    ]
    track_colors: dict[int, tuple[int, int, int]] = {}

    current_frame_idx = 0
    with tqdm(total=total_frames, desc="Annotating Video") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            tracked_dets_for_frame = tracked_results_by_frame.get(current_frame_idx, [])

            for track_id, track_obj in tracker.all_tracks_by_id.items():
                if not track_obj.detections:
                    continue

                trail_points_with_frames: list[tuple[tuple[float, float], int]] = []
                for det in track_obj.detections:
                    if det.frame_idx <= current_frame_idx and (current_frame_idx - det.frame_idx) < cfg.trail_length_frames:
                        trail_points_with_frames.append((det.center, det.frame_idx))

                trail_points_with_frames.sort(key=lambda x: x[1])

                if len(trail_points_with_frames) > 1:
                    if track_id not in track_colors:
                        track_colors[track_id] = track_color_palette[track_id % len(track_color_palette)]

                    base_color = track_colors[track_id]

                    for i in range(1, len(trail_points_with_frames)):
                        p1_center, _p1_frame_idx = trail_points_with_frames[i - 1]
                        p2_center, p2_frame_idx = trail_points_with_frames[i]

                        segment_age = current_frame_idx - p2_frame_idx
                        age_ratio = float(segment_age) / max(1, cfg.trail_length_frames - 1)
                        fade_factor = max(0.4, 1.0 - age_ratio)

                        faded_color = (
                            int(base_color[0] * fade_factor),
                            int(base_color[1] * fade_factor),
                            int(base_color[2] * fade_factor),
                        )

                        cv2.line(
                            frame,
                            (int(p1_center[0]), int(p1_center[1])),
                            (int(p2_center[0]), int(p2_center[1])),
                            faded_color,
                            4,
                        )

            for det, track_id in tracked_dets_for_frame:
                x1, y1, x2, y2 = det.bbox
                conf = det.confidence
                cls_id = det.cls

                if track_id not in track_colors:
                    track_colors[track_id] = track_color_palette[track_id % len(track_color_palette)]
                current_track_color = track_colors[track_id]

                cv2.rectangle(frame, (x1, y1), (x2, y2), current_track_color, 2)

                label = f"ID: {track_id} | Cls: {cls_id} | Conf: {conf:.2f}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.7
                font_thickness = 2
                text_size = cv2.getTextSize(label, font, font_scale, font_thickness)[0]

                text_x = x1
                text_y = y1 - 10 if y1 - 10 > 10 else y1 + text_size[1] + 10

                cv2.rectangle(
                    frame,
                    (text_x, text_y - text_size[1] - 5),
                    (text_x + text_size[0] + 5, text_y + 5),
                    (0, 0, 0),
                    -1,
                )
                cv2.putText(
                    frame,
                    label,
                    (text_x, text_y),
                    font,
                    font_scale,
                    (255, 255, 255),
                    font_thickness,
                    cv2.LINE_AA,
                )

            out.write(frame)
            current_frame_idx += 1
            pbar.update(1)

    cap.release()
    out.release()
