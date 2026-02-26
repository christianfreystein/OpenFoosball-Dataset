from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import supervision as sv
from tqdm import tqdm

from ..annotations.yolo_labels import write_yolo_label_file
from ..preprocessing.cropping import CropBox, Cropper, crop_frame, remap_sv_detections_to_full_frame


@dataclass
class ImageFolderInferenceOutput:
    output_dir: str
    yolo_labels_dir: Optional[str]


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


def infer_image_folder(
    *,
    input_dir: str,
    output_dir: str,
    detector_predict: callable,
    cropper: Optional[Cropper] = None,
    draw_crop_box: bool = False,
    crop_box_color_bgr: tuple[int, int, int] = (0, 255, 255),
    crop_box_thickness: int = 3,
    export_yolo_labels: bool = False,
    yolo_labels_dir: Optional[str] = None,
    class_names_by_id: Optional[dict[int, str]] = None,
    class_names_list: Optional[list[str]] = None,
) -> ImageFolderInferenceOutput:
    input_path = Path(input_dir).expanduser().resolve()
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    labels_dir_path: Optional[Path]
    if export_yolo_labels:
        labels_dir_path = Path(yolo_labels_dir).expanduser().resolve() if yolo_labels_dir else out_dir / "labels"
        labels_dir_path.mkdir(parents=True, exist_ok=True)
    else:
        labels_dir_path = None

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    files = [p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in image_exts]
    files.sort(key=lambda x: x.name)

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    with tqdm(total=len(files), desc="Processing images", unit="img") as pbar:
        for idx, img_path in enumerate(files):
            pbar.set_postfix(i=idx, file=img_path.name)

            frame_bgr = cv2.imread(str(img_path))
            if frame_bgr is None:
                pbar.update(1)
                continue

            h, w = frame_bgr.shape[:2]

            crop: Optional[CropBox] = cropper.get_crop(frame_bgr, idx) if cropper is not None else None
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

            out_img_path = out_dir / img_path.name
            cv2.imwrite(str(out_img_path), annotated)

            if labels_dir_path is not None:
                out_txt_path = labels_dir_path / (img_path.stem + ".txt")
                write_yolo_label_file(
                    output_txt_path=str(out_txt_path),
                    detections=detections,
                    image_width=w,
                    image_height=h,
                )

            pbar.update(1)

    return ImageFolderInferenceOutput(output_dir=str(out_dir), yolo_labels_dir=str(labels_dir_path) if labels_dir_path else None)
