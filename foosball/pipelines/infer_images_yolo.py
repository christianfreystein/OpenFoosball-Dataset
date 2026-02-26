from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
from tqdm import tqdm

from ..detection.ultralytics_yolo import UltralyticsYoloDetector
from ..pipelines.infer_images import ImageFolderInferenceOutput, infer_image_folder
from ..preprocessing.cropping import CropBox, crop_frame, remap_sv_detections_to_full_frame
from ..preprocessing.cropping import FixedMarginPctCropper
from ..preprocessing.playing_field_cropper_yolo import YoloPlayingFieldCropper


@dataclass
class YoloImageFolderInferenceConfig:
    input_dir: str
    output_dir: str
    yolo_model_path: str
    prediction_confidence: float
    crop_mode: str
    fixed_margin_left_pct: float = 0.05
    fixed_margin_right_pct: float = 0.05
    fixed_margin_top_pct: float = 0.05
    fixed_margin_bottom_pct: float = 0.05
    visualization_backend: str = "supervision"
    playing_field_model_path: Optional[str] = None
    playing_field_class_id: int = 0
    playing_field_confidence: float = 0.25
    playing_field_tolerance: float = 0.10
    playing_field_make_square: bool = True
    playing_field_refresh_every_n_frames: int = 50
    draw_crop_box: bool = True
    export_yolo_labels: bool = False
    yolo_labels_dir: Optional[str] = None


def run_yolo_image_folder_inference(cfg: YoloImageFolderInferenceConfig) -> ImageFolderInferenceOutput:
    detector = UltralyticsYoloDetector(cfg.yolo_model_path)

    mode = cfg.crop_mode.strip().lower()
    if mode == "fixed_margin":
        cropper = FixedMarginPctCropper(
            left_pct=cfg.fixed_margin_left_pct,
            right_pct=cfg.fixed_margin_right_pct,
            top_pct=cfg.fixed_margin_top_pct,
            bottom_pct=cfg.fixed_margin_bottom_pct,
        )
    elif mode == "playing_field_yolo":
        if not cfg.playing_field_model_path:
            raise ValueError("playing_field_model_path is required for crop_mode='playing_field_yolo'")
        cropper = YoloPlayingFieldCropper(
            model_path=cfg.playing_field_model_path,
            class_id=cfg.playing_field_class_id,
            confidence=cfg.playing_field_confidence,
            tolerance=cfg.playing_field_tolerance,
            make_square=cfg.playing_field_make_square,
            refresh_every_n_frames=cfg.playing_field_refresh_every_n_frames,
        )
    else:
        raise ValueError("crop_mode must be one of: fixed_margin, playing_field_yolo")

    def predict(frame_bgr):
        return detector.predict(frame_bgr, conf=cfg.prediction_confidence)

    backend = cfg.visualization_backend.strip().lower()
    if backend not in {"supervision", "ultralytics"}:
        raise ValueError("visualization_backend must be one of: supervision, ultralytics")

    if backend == "ultralytics":
        input_path = Path(cfg.input_dir).expanduser().resolve()
        out_dir = Path(cfg.output_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        labels_dir_path: Optional[Path]
        if cfg.export_yolo_labels:
            labels_dir_path = Path(cfg.yolo_labels_dir).expanduser().resolve() if cfg.yolo_labels_dir else out_dir / "labels"
            labels_dir_path.mkdir(parents=True, exist_ok=True)
        else:
            labels_dir_path = None

        image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
        files = [p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in image_exts]
        files.sort(key=lambda x: x.name)

        with tqdm(total=len(files), desc="Processing images", unit="img") as pbar:
            for idx, img_path in enumerate(files):
                pbar.set_postfix(i=idx, file=img_path.name)

                frame_bgr = cv2.imread(str(img_path))
                if frame_bgr is None:
                    pbar.update(1)
                    continue

                h, w = frame_bgr.shape[:2]

                crop: Optional[CropBox] = cropper.get_crop(frame_bgr, idx) if cropper is not None else None
                cropped_bgr = crop_frame(frame_bgr, crop) if crop is not None else frame_bgr

                result = detector.predict_result(cropped_bgr, conf=cfg.prediction_confidence)
                detections = detector._detections_from_ultralytics_result(result)
                if crop is not None:
                    detections = remap_sv_detections_to_full_frame(detections, crop)

                annotated_full = frame_bgr.copy()
                annotated_crop = result.plot()

                if crop is None:
                    annotated_full = annotated_crop
                else:
                    x_min, y_min, x_max, y_max = crop.as_tuple()
                    annotated_full[y_min:y_max, x_min:x_max] = annotated_crop
                    if cfg.draw_crop_box:
                        cv2.rectangle(annotated_full, (x_min, y_min), (x_max, y_max), (0, 255, 255), 3)

                out_img_path = out_dir / img_path.name
                cv2.imwrite(str(out_img_path), annotated_full)

                if labels_dir_path is not None:
                    from ..annotations.yolo_labels import write_yolo_label_file

                    out_txt_path = labels_dir_path / (img_path.stem + ".txt")
                    write_yolo_label_file(
                        output_txt_path=str(out_txt_path),
                        detections=detections,
                        image_width=w,
                        image_height=h,
                    )

                pbar.update(1)

        return ImageFolderInferenceOutput(output_dir=str(out_dir), yolo_labels_dir=str(labels_dir_path) if labels_dir_path else None)

    return infer_image_folder(
        input_dir=cfg.input_dir,
        output_dir=cfg.output_dir,
        detector_predict=predict,
        cropper=cropper,
        draw_crop_box=cfg.draw_crop_box,
        export_yolo_labels=cfg.export_yolo_labels,
        yolo_labels_dir=cfg.yolo_labels_dir,
        class_names_by_id=detector.class_names,
    )
