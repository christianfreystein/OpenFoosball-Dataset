from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from ultralytics import YOLO

from .cropping import CropBox


@dataclass
class YoloPlayingFieldCropper:
    model_path: str
    class_id: int
    confidence: float
    tolerance: float
    make_square: bool
    refresh_every_n_frames: int

    def __post_init__(self) -> None:
        self._model = YOLO(self.model_path)
        self._last_crop: Optional[CropBox] = None

    def _compute_crop(self, frame_bgr: np.ndarray) -> Optional[CropBox]:
        h_img, w_img = frame_bgr.shape[:2]

        results = self._model.predict(frame_bgr, verbose=False, conf=self.confidence)

        best_xywh = None
        max_conf = -1.0
        if results and len(results[0].boxes) > 0:
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                if cls_id == self.class_id and conf > max_conf:
                    max_conf = conf
                    best_xywh = box.xywh[0].cpu().numpy()

        if best_xywh is None:
            return None

        cx, cy, w, h = best_xywh

        w_expanded = float(w) * (1.0 + self.tolerance)
        h_expanded = float(h) * (1.0 + self.tolerance)

        if self.make_square:
            side = max(w_expanded, h_expanded)
            w_final = side
            h_final = side
        else:
            w_final = w_expanded
            h_final = h_expanded

        x_min = int(cx - w_final / 2)
        y_min = int(cy - h_final / 2)
        x_max = int(cx + w_final / 2)
        y_max = int(cy + h_final / 2)

        return CropBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max).clamp(w_img, h_img)

    def get_crop(self, frame_bgr: np.ndarray, frame_index: int) -> Optional[CropBox]:
        should_refresh = frame_index == 0 or (
            self.refresh_every_n_frames is not None
            and self.refresh_every_n_frames > 0
            and frame_index % self.refresh_every_n_frames == 0
        )

        if should_refresh:
            crop = self._compute_crop(frame_bgr)
            if crop is not None:
                self._last_crop = crop

        return self._last_crop
