from __future__ import annotations

from pathlib import Path

import numpy as np
import supervision as sv


def _xyxy_to_normalized_xywh(xyxy: np.ndarray, *, w: int, h: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    xc = x1 + bw / 2.0
    yc = y1 + bh / 2.0
    return xc / w, yc / h, bw / w, bh / h


def write_yolo_label_file(
    *,
    output_txt_path: str,
    detections: sv.Detections,
    image_width: int,
    image_height: int,
) -> None:
    path = Path(output_txt_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if detections.xyxy is None or len(detections) == 0:
        path.write_text("", encoding="utf-8")
        return

    lines: list[str] = []
    for xyxy, cls in zip(detections.xyxy, detections.class_id):
        class_id = int(cls) if cls is not None else 0
        xc, yc, bw, bh = _xyxy_to_normalized_xywh(xyxy, w=image_width, h=image_height)
        lines.append(f"{class_id} {xc:.8f} {yc:.8f} {bw:.8f} {bh:.8f}")

    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
