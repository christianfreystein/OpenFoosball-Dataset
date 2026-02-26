from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, Tuple

import numpy as np
import supervision as sv


@dataclass(frozen=True)
class CropBox:
    x_min: int
    y_min: int
    x_max: int
    y_max: int

    def clamp(self, w: int, h: int) -> "CropBox":
        return CropBox(
            x_min=max(0, min(self.x_min, w)),
            y_min=max(0, min(self.y_min, h)),
            x_max=max(0, min(self.x_max, w)),
            y_max=max(0, min(self.y_max, h)),
        )

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return self.x_min, self.y_min, self.x_max, self.y_max


class Cropper(Protocol):
    def get_crop(self, frame_bgr: np.ndarray, frame_index: int) -> Optional[CropBox]:
        ...


@dataclass
class FixedMarginPctCropper:
    left_pct: float
    right_pct: float
    top_pct: float
    bottom_pct: float

    def get_crop(self, frame_bgr: np.ndarray, frame_index: int) -> Optional[CropBox]:
        h, w = frame_bgr.shape[:2]

        x_min = int(round(w * self.left_pct))
        x_max = int(round(w * (1.0 - self.right_pct)))
        y_min = int(round(h * self.top_pct))
        y_max = int(round(h * (1.0 - self.bottom_pct)))

        return CropBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max).clamp(w, h)


@dataclass
class FixedPixelsCropper:
    left_px: int
    right_px: int
    top_px: int
    bottom_px: int

    def get_crop(self, frame_bgr: np.ndarray, frame_index: int) -> Optional[CropBox]:
        h, w = frame_bgr.shape[:2]

        x_min = self.left_px
        x_max = w - self.right_px
        y_min = self.top_px
        y_max = h - self.bottom_px

        return CropBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max).clamp(w, h)


def crop_frame(frame_bgr: np.ndarray, crop: CropBox) -> np.ndarray:
    x_min, y_min, x_max, y_max = crop.as_tuple()
    return frame_bgr[y_min:y_max, x_min:x_max]


def remap_xyxy_to_full_frame(xyxy: np.ndarray, crop: CropBox) -> np.ndarray:
    if xyxy.size == 0:
        return xyxy

    remapped = xyxy.copy()
    remapped[:, [0, 2]] += crop.x_min
    remapped[:, [1, 3]] += crop.y_min
    return remapped


def remap_sv_detections_to_full_frame(detections: sv.Detections, crop: CropBox) -> sv.Detections:
    if detections.xyxy is None or len(detections) == 0:
        return detections

    remapped = detections
    remapped.xyxy = remap_xyxy_to_full_frame(remapped.xyxy, crop)
    return remapped
