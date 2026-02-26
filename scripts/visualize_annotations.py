from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

COLORS = [
    (0, 255, 0),
    (0, 0, 255),
    (255, 0, 0),
    (0, 255, 255),
    (255, 0, 255),
    (255, 255, 0),
    (128, 0, 255),
    (255, 128, 0),
    (0, 128, 255),
    (128, 255, 0),
]


def _load_class_names(base_dir: Path) -> Dict[int, str]:
    names_file = base_dir / "obj.names"
    if not names_file.exists():
        return {}
    class_names: Dict[int, str] = {}
    with names_file.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            name = line.strip()
            if name:
                class_names[idx] = name
    return class_names


def _parse_yolo_label(label_path: Path, img_w: int, img_h: int) -> List[Tuple[int, int, int, int, int]]:
    boxes = []
    if not label_path.exists():
        return boxes
    with label_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                class_id = int(parts[0])
                xc, yc, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            except ValueError:
                continue
            x1 = int((xc - w / 2) * img_w)
            y1 = int((yc - h / 2) * img_h)
            x2 = int((xc + w / 2) * img_w)
            y2 = int((yc + h / 2) * img_h)
            boxes.append((class_id, x1, y1, x2, y2))
    return boxes


def _draw_boxes(
    image: np.ndarray,
    boxes: List[Tuple[int, int, int, int, int]],
    class_names: Dict[int, str],
) -> np.ndarray:
    annotated = image.copy()
    for class_id, x1, y1, x2, y2 in boxes:
        color = COLORS[class_id % len(COLORS)]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        label = class_names.get(class_id, str(class_id))
        text = f"{label} ({class_id})"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

        ty = max(y1 - 6, th + 4)
        cv2.rectangle(annotated, (x1, ty - th - 4), (x1 + tw + 4, ty + baseline), color, -1)
        cv2.putText(annotated, text, (x1 + 2, ty - 2), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)

    return annotated


def _find_image_label_pairs(base_dir: Path) -> List[Tuple[Path, Path, str]]:
    images_dir = base_dir / "images"
    labels_dir = base_dir / "labels"

    pairs: List[Tuple[Path, Path, str]] = []

    if images_dir.is_dir() and labels_dir.is_dir():
        for sub in sorted(images_dir.iterdir()):
            if sub.is_dir():
                label_sub = labels_dir / sub.name
                for img_path in sorted(sub.iterdir()):
                    if img_path.suffix.lower() in IMAGE_EXTENSIONS:
                        lbl_path = label_sub / f"{img_path.stem}.txt"
                        rel = f"{sub.name}/{img_path.name}"
                        pairs.append((img_path, lbl_path, rel))
            elif sub.suffix.lower() in IMAGE_EXTENSIONS:
                lbl_path = labels_dir / f"{sub.stem}.txt"
                rel = sub.name
                pairs.append((sub, lbl_path, rel))
    else:
        for img_path in sorted(base_dir.iterdir()):
            if img_path.suffix.lower() in IMAGE_EXTENSIONS:
                lbl_path = base_dir / f"{img_path.stem}.txt"
                rel = img_path.name
                pairs.append((img_path, lbl_path, rel))

    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize YOLO bounding box annotations on images."
    )
    parser.add_argument(
        "base_folder",
        type=str,
        help="Base folder containing images/ and labels/ subdirectories.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output folder for annotated images. Default: <base_folder>/visualized_annotations",
    )
    args = parser.parse_args()

    base_dir = Path(args.base_folder)
    if not base_dir.is_dir():
        print(f"Error: {base_dir} is not a directory.")
        sys.exit(1)

    output_dir = Path(args.output) if args.output else base_dir / "visualized_annotations"

    class_names = _load_class_names(base_dir)
    if class_names:
        print(f"  Classes: {class_names}")
    else:
        print("  No obj.names found — using class IDs only.")

    pairs = _find_image_label_pairs(base_dir)
    if not pairs:
        print("  No image/label pairs found.")
        sys.exit(0)

    print(f"  Found {len(pairs)} images to annotate.")
    print(f"  Output: {output_dir}")

    processed = 0
    for img_path, lbl_path, rel_name in pairs:
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"  Warning: could not read {img_path}")
            continue

        h, w = image.shape[:2]
        boxes = _parse_yolo_label(lbl_path, w, h)
        annotated = _draw_boxes(image, boxes, class_names)

        out_path = output_dir / rel_name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), annotated)
        processed += 1

    print(f"  Done. {processed} annotated images saved to: {output_dir}")


if __name__ == "__main__":
    main()
