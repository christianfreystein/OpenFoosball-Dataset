from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml


@dataclass
class CropConfig:
    method: str = "none"
    playing_field_model_path: Optional[str] = None
    playing_field_class_id: int = 0
    playing_field_confidence: float = 0.25
    playing_field_tolerance: float = 0.10
    playing_field_make_square: bool = True
    fixed_margin: Optional[List[float]] = None


@dataclass
class BackgroundConfig:
    count: int = 0
    method: str = "random"  # "random", "strided", or "class-balanced"


@dataclass
class SamplingEntry:
    folder_name: str
    count: Any  # int or "all"
    method: str = "random"


@dataclass
class DatasetRecipe:
    project_name: str
    input_dir: str
    output_dir: str

    seed: int = 42
    target_size: Tuple[int, int] = (640, 640)

    split_file: Optional[str] = None
    split_ratios: Dict[str, float] = field(default_factory=lambda: {
        "train": 0.7, "val": 0.2, "test": 0.1,
    })

    original_classes: Dict[int, str] = field(default_factory=dict)
    new_classes: Dict[int, str] = field(default_factory=dict)
    class_mapping: Dict[int, int] = field(default_factory=dict)
    exclude_classes: List[int] = field(default_factory=list)

    background: BackgroundConfig = field(default_factory=BackgroundConfig)

    crop: CropConfig = field(default_factory=CropConfig)

    sampling: Dict[str, SamplingEntry] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.input_dir:
            raise ValueError("input_dir is required")
        if not self.output_dir:
            raise ValueError("output_dir is required")

        input_path = Path(self.input_dir)
        if not input_path.exists():
            raise FileNotFoundError(f"input_dir does not exist: {input_path}")
        if not (input_path / "images").exists():
            raise FileNotFoundError(f"input_dir/images does not exist: {input_path / 'images'}")
        if not (input_path / "labels").exists():
            raise FileNotFoundError(f"input_dir/labels does not exist: {input_path / 'labels'}")

        ratios_sum = sum(self.split_ratios.values())
        if abs(ratios_sum - 1.0) > 1e-6:
            raise ValueError(f"split_ratios must sum to 1.0, got {ratios_sum}")

        for orig_id in self.class_mapping:
            if orig_id not in self.original_classes:
                raise ValueError(
                    f"class_mapping references original class {orig_id} "
                    f"which is not defined in original_classes"
                )
            new_id = self.class_mapping[orig_id]
            if new_id not in self.new_classes:
                raise ValueError(
                    f"class_mapping maps {orig_id} -> {new_id} "
                    f"but {new_id} is not defined in new_classes"
                )

        for exc_id in self.exclude_classes:
            if exc_id not in self.original_classes:
                raise ValueError(
                    f"exclude_classes references class {exc_id} "
                    f"which is not defined in original_classes"
                )

        crop_method = self.crop.method.strip().lower()
        if crop_method not in ("none", "fixed_margin", "playing_field_yolo"):
            raise ValueError(
                f"crop.method must be one of: none, fixed_margin, playing_field_yolo — got '{self.crop.method}'"
            )
        if crop_method == "playing_field_yolo" and not self.crop.playing_field_model_path:
            raise ValueError("crop.playing_field_model_path is required when crop.method is 'playing_field_yolo'")


def load_recipe(yaml_path: str) -> DatasetRecipe:
    path = Path(yaml_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Recipe file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError("Recipe YAML must be a mapping at the top level")

    crop_raw = raw.pop("crop", {}) or {}
    crop_cfg = CropConfig(
        method=crop_raw.get("method", "none"),
        playing_field_model_path=crop_raw.get("playing_field_model_path"),
        playing_field_class_id=crop_raw.get("playing_field_class_id", 0),
        playing_field_confidence=crop_raw.get("playing_field_confidence", 0.25),
        playing_field_tolerance=crop_raw.get("playing_field_tolerance", 0.10),
        playing_field_make_square=crop_raw.get("playing_field_make_square", True),
        fixed_margin=crop_raw.get("fixed_margin"),
    )

    sampling_raw: Dict[str, Any] = raw.pop("sampling", {}) or {}
    sampling: Dict[str, SamplingEntry] = {}
    for folder_name, entry in sampling_raw.items():
        if isinstance(entry, dict):
            sampling[folder_name] = SamplingEntry(
                folder_name=folder_name,
                count=entry.get("count", "all"),
                method=entry.get("method", "random"),
            )

    original_classes_raw = raw.pop("original_classes", {}) or {}
    original_classes = {int(k): str(v) for k, v in original_classes_raw.items()}

    new_classes_raw = raw.pop("new_classes", {}) or {}
    new_classes = {int(k): str(v) for k, v in new_classes_raw.items()}

    class_mapping_raw = raw.pop("class_mapping", {}) or {}
    class_mapping = {int(k): int(v) for k, v in class_mapping_raw.items()}

    exclude_classes_raw = raw.pop("exclude_classes", []) or []
    exclude_classes = [int(x) for x in exclude_classes_raw]

    split_ratios_raw = raw.pop("split_ratios", {"train": 0.7, "val": 0.2, "test": 0.1})

    target_size_raw = raw.pop("target_size", [640, 640])
    target_size = (int(target_size_raw[0]), int(target_size_raw[1]))

    bg_raw = raw.pop("background", {}) or {}
    bg_cfg = BackgroundConfig(
        count=int(bg_raw.get("count", 0)),
        method=bg_raw.get("method", "random"),
    )

    recipe = DatasetRecipe(
        project_name=raw.get("project_name", "dataset"),
        input_dir=raw.get("input_dir", ""),
        output_dir=raw.get("output_dir", ""),
        seed=int(raw.get("seed", 42)),
        target_size=target_size,
        split_file=raw.get("split_file"),
        split_ratios=split_ratios_raw,
        original_classes=original_classes,
        new_classes=new_classes,
        class_mapping=class_mapping,
        exclude_classes=exclude_classes,
        background=bg_cfg,
        crop=crop_cfg,
        sampling=sampling,
    )

    recipe.validate()
    return recipe
