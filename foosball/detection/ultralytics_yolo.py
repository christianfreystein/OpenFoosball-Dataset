from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import supervision as sv
from ultralytics import YOLO


@dataclass
class UltralyticsYoloDetector:
    model_path: str

    def __post_init__(self) -> None:
        self._model = YOLO(self.model_path)
        self.class_names: dict[int, str] = getattr(self._model, "names", {})

    @staticmethod
    def _detections_from_ultralytics_result(result: Any) -> sv.Detections:
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return sv.Detections.empty()

        xyxy = boxes.xyxy.cpu().numpy()
        confidence = boxes.conf.cpu().numpy()
        class_id = boxes.cls.cpu().numpy().astype(int)

        return sv.Detections(xyxy=xyxy, confidence=confidence, class_id=class_id)

    def predict(self, frame_bgr, *, conf: float) -> sv.Detections:
        results = self._model.predict(frame_bgr, verbose=False, conf=conf)
        return self._detections_from_ultralytics_result(results[0])

    def predict_result(self, frame_bgr, *, conf: float) -> Any:
        results = self._model.predict(frame_bgr, verbose=False, conf=conf)
        return results[0]
