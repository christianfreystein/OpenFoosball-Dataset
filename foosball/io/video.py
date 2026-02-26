from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2


def p(path: str) -> Path:
    return Path(path).expanduser().resolve()


def create_video_writer(
    output_path: Path,
    *,
    fps: float,
    size: tuple[int, int],
    output_fourcc: Optional[str] = None,
    enable_h264: bool = False,
) -> cv2.VideoWriter:
    fourcc_candidates: list[Optional[str]] = []
    if output_fourcc:
        fourcc_candidates.append(output_fourcc)
    else:
        fourcc_candidates.append("mp4v")
        if enable_h264:
            fourcc_candidates.extend(["avc1", "H264", "X264"])

    for code in fourcc_candidates:
        if not code:
            continue
        fourcc = cv2.VideoWriter_fourcc(*code)
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, size)
        if writer.isOpened():
            return writer
        writer.release()

    raise RuntimeError(f"Could not create video writer for: {output_path}")
