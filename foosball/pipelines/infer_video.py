from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

import cv2
import numpy as np
import supervision as sv
from tqdm import tqdm

from ..annotations.foosball_json import FoosballJsonWriter
from ..io.video import create_video_writer, p
from ..preprocessing.cropping import CropBox, Cropper, crop_frame, remap_sv_detections_to_full_frame


@dataclass
class VideoInferenceOutput:
    output_video_path: str
    output_json_path: Optional[str]


def _labels_from_detections(
    detections: sv.Detections,
    *,
    class_names_by_id: Optional[dict[int, str]] = None,
    class_names_list: Optional[list[str]] = None,
) -> list[str]:
    labels: list[str] = []
    for class_id, confidence in zip(detections.class_id, detections.confidence):
        if class_id is None:
            name = "object"
        else:
            idx = int(class_id)
            if class_names_by_id is not None:
                name = class_names_by_id.get(idx, str(idx))
            elif class_names_list is not None:
                name = class_names_list[idx] if 0 <= idx < len(class_names_list) else str(idx)
            else:
                name = str(idx)

        labels.append(f"{name} {float(confidence):.2f}")
    return labels


def infer_video(
    *,
    input_video_path: str,
    output_video_path: str,
    detector_predict: Callable[[np.ndarray], sv.Detections],
    cropper: Optional[Cropper] = None,
    draw_crop_box: bool = False,
    crop_box_color_bgr: tuple[int, int, int] = (0, 255, 255),
    crop_box_thickness: int = 3,
    output_fps: Optional[float] = None,
    output_fourcc: Optional[str] = None,
    enable_h264: bool = False,
    json_output_path: Optional[str] = None,
    write_inference_speed: Optional[Callable[[], Optional[dict[str, Any]]]] = None,
    class_names_by_id: Optional[dict[int, str]] = None,
    class_names_list: Optional[list[str]] = None,
) -> VideoInferenceOutput:
    input_path = p(input_video_path)
    output_path = p(output_video_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_path}")

    total_frames_raw = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    total_frames = int(total_frames_raw) if total_frames_raw and total_frames_raw > 0 else None

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = float(output_fps if output_fps is not None else (src_fps if src_fps and src_fps > 0 else 30.0))

    ok, first_frame_bgr = cap.read()
    if not ok or first_frame_bgr is None:
        raise RuntimeError(f"Could not read first frame from video: {input_path}")

    frame_h, frame_w = first_frame_bgr.shape[:2]
    writer = create_video_writer(
        output_path,
        fps=fps,
        size=(frame_w, frame_h),
        output_fourcc=output_fourcc,
        enable_h264=enable_h264,
    )

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    json_writer = FoosballJsonWriter(json_output_path) if json_output_path else None

    def process_frame(frame_bgr: np.ndarray, frame_index: int) -> None:
        crop: Optional[CropBox] = cropper.get_crop(frame_bgr, frame_index) if cropper is not None else None

        if crop is not None:
            cropped_bgr = crop_frame(frame_bgr, crop)
        else:
            cropped_bgr = frame_bgr

        detections = detector_predict(cropped_bgr)

        if crop is not None:
            detections = remap_sv_detections_to_full_frame(detections, crop)

        annotated = frame_bgr.copy()

        if draw_crop_box and crop is not None:
            x_min, y_min, x_max, y_max = crop.as_tuple()
            cv2.rectangle(
                annotated,
                (x_min, y_min),
                (x_max, y_max),
                crop_box_color_bgr,
                thickness=crop_box_thickness,
            )

        annotated = box_annotator.annotate(annotated, detections)
        annotated = label_annotator.annotate(
            annotated,
            detections,
            _labels_from_detections(
                detections,
                class_names_by_id=class_names_by_id,
                class_names_list=class_names_list,
            ),
        )

        writer.write(annotated)

        if json_writer is not None:
            inference_speed = write_inference_speed() if write_inference_speed is not None else None
            json_writer.add_frame(
                frame_index=frame_index,
                detections=detections,
                frame_w=frame_w,
                frame_h=frame_h,
                inference_speed=inference_speed,
            )

    frame_bgr = first_frame_bgr
    frame_index = 0
    with tqdm(total=total_frames, desc="Processing frames", unit="frame") as pbar:
        while True:
            pbar.set_postfix(frame=frame_index)
            process_frame(frame_bgr, frame_index)
            frame_index += 1
            pbar.update(1)

            ok, frame_bgr = cap.read()
            if not ok:
                break

    cap.release()
    writer.release()

    if json_writer is not None:
        json_writer.save()

    return VideoInferenceOutput(output_video_path=str(output_path), output_json_path=json_output_path)
