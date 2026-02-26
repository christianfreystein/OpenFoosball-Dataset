from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
from tqdm import tqdm

from ..preprocessing.cropping import CropBox, FixedMarginPctCropper
from ..preprocessing.playing_field_cropper_yolo import YoloPlayingFieldCropper
from .config import DatasetRecipe
from .selection import SelectedFile, SelectionResult

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _find_image_file(images_dir: Path, folder: str, stem: str) -> Optional[Path]:
    folder_path = images_dir / folder
    for ext in IMAGE_EXTENSIONS:
        candidate = folder_path / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def _load_yolo_labels(label_path: Path) -> List[List[float]]:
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
                x_center, y_center, w, h = (float(v) for v in parts[1:5])
            except ValueError:
                continue

            x_min = max(0.0, x_center - w / 2)
            y_min = max(0.0, y_center - h / 2)
            x_max = min(1.0, x_center + w / 2)
            y_max = min(1.0, y_center + h / 2)

            if x_max > x_min and y_max > y_min:
                boxes.append([x_min, y_min, x_max, y_max, float(class_id)])
    return boxes


def _save_yolo_labels(output_path: Path, boxes: List[List[float]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for box in boxes:
            x_min, y_min, x_max, y_max, class_id = box
            x_center = (x_min + x_max) / 2
            y_center = (y_min + y_max) / 2
            width = x_max - x_min
            height = y_max - y_min

            x_center = np.clip(x_center, 0.0, 1.0)
            y_center = np.clip(y_center, 0.0, 1.0)
            width = np.clip(width, 0.0, 1.0)
            height = np.clip(height, 0.0, 1.0)

            if width > 0.001 and height > 0.001:
                f.write(f"{int(class_id)} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")


def _remap_class_ids(
    boxes: List[List[float]],
    class_mapping: Dict[int, int],
    exclude_classes: set,
) -> List[List[float]]:
    remapped = []
    for box in boxes:
        orig_id = int(box[4])
        if orig_id in exclude_classes:
            continue
        if orig_id in class_mapping:
            new_id = class_mapping[orig_id]
            remapped.append([box[0], box[1], box[2], box[3], float(new_id)])
    return remapped


def _build_cropper(recipe: DatasetRecipe):
    method = recipe.crop.method.strip().lower()

    if method == "none":
        return None

    if method == "fixed_margin":
        margins = recipe.crop.fixed_margin or [0.05, 0.05, 0.05, 0.05]
        return FixedMarginPctCropper(
            top_pct=margins[0],
            bottom_pct=margins[1],
            left_pct=margins[2],
            right_pct=margins[3],
        )

    if method == "playing_field_yolo":
        return YoloPlayingFieldCropper(
            model_path=recipe.crop.playing_field_model_path,
            class_id=recipe.crop.playing_field_class_id,
            confidence=recipe.crop.playing_field_confidence,
            tolerance=recipe.crop.playing_field_tolerance,
            make_square=recipe.crop.playing_field_make_square,
            refresh_every_n_frames=0,
        )

    raise ValueError(f"Unknown crop method: {method}")


def _try_transform(
    image: np.ndarray,
    bboxes_albu: List[List[float]],
    class_ids: List[float],
    crop_box: Optional[CropBox],
    target_h: int,
    target_w: int,
) -> Tuple[Optional[np.ndarray], List[List[float]], bool]:
    steps: list = []
    used_crop = False

    if crop_box is not None:
        x_min, y_min, x_max, y_max = crop_box.as_tuple()
        if x_max > x_min and y_max > y_min:
            steps.append(A.Crop(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max))
            used_crop = True

    target_side = max(target_h, target_w)
    steps.append(A.LongestMaxSize(max_size=target_side))
    steps.append(A.PadIfNeeded(
        min_height=target_h,
        min_width=target_w,
        border_mode=cv2.BORDER_CONSTANT,
        fill=0,
        position="center",
    ))

    transform = A.Compose(
        steps,
        bbox_params=A.BboxParams(
            format="albumentations",
            label_fields=["class_ids"],
            min_area=1,
            min_visibility=0.01,
        ),
    )

    try:
        augmented = transform(image=image, bboxes=bboxes_albu, class_ids=class_ids)
        final_bboxes = [
            list(bbox) + [cid]
            for bbox, cid in zip(augmented["bboxes"], augmented["class_ids"])
        ]
        return augmented["image"], final_bboxes, used_crop
    except Exception:
        if used_crop:
            return _try_transform(image, bboxes_albu, class_ids, None, target_h, target_w)
        return None, [], False


def run_geometry(recipe: DatasetRecipe, selection: SelectionResult) -> None:
    input_path = Path(recipe.input_dir)
    output_path = Path(recipe.output_dir)
    images_dir = input_path / "images"
    labels_dir = input_path / "labels"

    target_h, target_w = recipe.target_size

    cropper = _build_cropper(recipe)

    exclude_set = set(recipe.exclude_classes)
    all_files = selection.all_files()

    skipped = 0
    warnings = []

    for sel in tqdm(all_files, desc="Processing images", unit="img"):
        img_path = _find_image_file(images_dir, sel.folder, sel.stem)
        if img_path is None:
            warnings.append(f"Image not found: {sel.folder}/{sel.stem}")
            skipped += 1
            continue

        image = cv2.imread(str(img_path))
        if image is None:
            warnings.append(f"Failed to read image: {img_path}")
            skipped += 1
            continue

        label_path = labels_dir / sel.folder / f"{sel.stem}.txt"
        raw_boxes = _load_yolo_labels(label_path)
        remapped_boxes = _remap_class_ids(raw_boxes, recipe.class_mapping, exclude_set)

        h_img, w_img = image.shape[:2]

        crop_box: Optional[CropBox] = None
        if cropper is not None:
            crop_box = cropper.get_crop(image, 0)
            if crop_box is not None:
                crop_box = crop_box.clamp(w_img, h_img)

        class_ids = [box[4] for box in remapped_boxes]
        bboxes_albu = [box[:4] for box in remapped_boxes]
        had_labels = len(remapped_boxes) > 0

        final_image, final_bboxes, used_crop = _try_transform(
            image, bboxes_albu, class_ids, crop_box, target_h, target_w,
        )

        if final_image is not None and had_labels and len(final_bboxes) == 0 and crop_box is not None:
            warnings.append(
                f"Crop dropped all labels for {sel.folder}/{sel.stem} — retrying without crop"
            )
            final_image, final_bboxes, used_crop = _try_transform(
                image, bboxes_albu, class_ids, None, target_h, target_w,
            )

        if final_image is None:
            warnings.append(f"Transform failed for {sel.folder}/{sel.stem}")
            skipped += 1
            continue

        out_img_dir = output_path / "images" / sel.split
        out_lbl_dir = output_path / "labels" / sel.split
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        out_img_path = out_img_dir / f"{sel.stem}{img_path.suffix}"
        out_lbl_path = out_lbl_dir / f"{sel.stem}.txt"

        cv2.imwrite(str(out_img_path), final_image)
        _save_yolo_labels(out_lbl_path, final_bboxes)

    if warnings:
        print(f"\n  Warnings ({len(warnings)}):")
        for w in warnings[:20]:
            print(f"    - {w}")
        if len(warnings) > 20:
            print(f"    ... and {len(warnings) - 20} more")

    if skipped:
        print(f"  Skipped {skipped} files due to errors.")

    print(f"  Geometry stage complete. Processed {len(all_files) - skipped} files.")
