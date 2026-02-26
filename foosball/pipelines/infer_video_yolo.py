from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..detection.ultralytics_yolo import UltralyticsYoloDetector
from ..pipelines.infer_video import VideoInferenceOutput, infer_video
from ..preprocessing.cropping import FixedMarginPctCropper
from ..preprocessing.playing_field_cropper_yolo import YoloPlayingFieldCropper


@dataclass
class YoloVideoInferenceConfig:
    input_video_path: str
    output_video_path: str
    yolo_model_path: str
    prediction_confidence: float
    crop_mode: str
    fixed_margin_left_pct: float = 0.05
    fixed_margin_right_pct: float = 0.05
    fixed_margin_top_pct: float = 0.05
    fixed_margin_bottom_pct: float = 0.05
    playing_field_model_path: Optional[str] = None
    playing_field_class_id: int = 0
    playing_field_confidence: float = 0.25
    playing_field_tolerance: float = 0.10
    playing_field_make_square: bool = True
    playing_field_refresh_every_n_frames: int = 50
    draw_crop_box: bool = True
    output_fps: Optional[float] = None
    output_fourcc: Optional[str] = None
    enable_h264: bool = False
    json_output_path: Optional[str] = None


def run_yolo_video_inference(cfg: YoloVideoInferenceConfig) -> VideoInferenceOutput:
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

    last_speed = {"preprocess": None, "inference": None, "postprocess": None}

    def predict(frame_bgr):
        nonlocal last_speed
        results = detector._model.predict(frame_bgr, verbose=False, conf=cfg.prediction_confidence)
        last_speed = results[0].speed
        return detector._detections_from_ultralytics_result(results[0])

    def get_speed():
        return last_speed

    return infer_video(
        input_video_path=cfg.input_video_path,
        output_video_path=cfg.output_video_path,
        detector_predict=predict,
        cropper=cropper,
        draw_crop_box=cfg.draw_crop_box,
        output_fps=cfg.output_fps,
        output_fourcc=cfg.output_fourcc,
        enable_h264=cfg.enable_h264,
        json_output_path=cfg.json_output_path,
        write_inference_speed=get_speed if cfg.json_output_path else None,
        class_names_by_id=detector.class_names,
    )
