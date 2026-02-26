from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from .config import DatasetRecipe, SamplingEntry


def _parse_label_file(label_path: Path) -> List[int]:
    class_ids = []
    if not label_path.exists():
        return class_ids
    with label_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            try:
                class_ids.append(int(parts[0]))
            except ValueError:
                continue
    return class_ids

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class FolderInfo:
    folder_name: str
    image_files: List[str] = field(default_factory=list)
    label_files: List[str] = field(default_factory=list)
    matched_stems: List[str] = field(default_factory=list)
    unmatched_images: List[str] = field(default_factory=list)
    unmatched_labels: List[str] = field(default_factory=list)
    class_counts: Dict[int, int] = field(default_factory=lambda: defaultdict(int))
    empty_label_stems: List[str] = field(default_factory=list)
    excluded_only_stems: List[str] = field(default_factory=list)


@dataclass
class AuditPlan:
    folders: Dict[str, FolderInfo] = field(default_factory=dict)
    selected_per_folder: Dict[str, int] = field(default_factory=dict)
    total_selected: int = 0
    total_background: int = 0
    new_class_counts: Dict[int, int] = field(default_factory=lambda: defaultdict(int))
    original_class_counts: Dict[int, int] = field(default_factory=lambda: defaultdict(int))
    total_excluded: int = 0
    total_empty: int = 0


def _scan_folder(
    images_dir: Path,
    labels_dir: Path,
    folder_name: str,
    recipe: DatasetRecipe,
) -> FolderInfo:
    info = FolderInfo(folder_name=folder_name)

    img_folder = images_dir / folder_name
    lbl_folder = labels_dir / folder_name

    if img_folder.is_dir():
        info.image_files = sorted(
            f.name for f in img_folder.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        )

    if lbl_folder.is_dir():
        info.label_files = sorted(
            f.name for f in lbl_folder.iterdir()
            if f.is_file() and f.suffix.lower() == ".txt"
        )

    img_stems = {os.path.splitext(f)[0] for f in info.image_files}
    lbl_stems = {os.path.splitext(f)[0] for f in info.label_files}

    matched = sorted(img_stems & lbl_stems)
    info.matched_stems = matched
    info.unmatched_images = sorted(img_stems - lbl_stems)
    info.unmatched_labels = sorted(lbl_stems - img_stems)

    exclude_set = set(recipe.exclude_classes)

    for stem in matched:
        label_path = lbl_folder / f"{stem}.txt"
        class_ids = _parse_label_file(label_path)

        if len(class_ids) == 0:
            info.empty_label_stems.append(stem)
            continue

        all_excluded = all(cid in exclude_set for cid in class_ids)
        if all_excluded:
            info.excluded_only_stems.append(stem)
            continue

        for cid in class_ids:
            if cid not in exclude_set:
                info.class_counts[cid] += 1

    return info


def _compute_selected_count(
    folder_info: FolderInfo,
    sampling_entry: SamplingEntry | None,
) -> int:
    usable = len(folder_info.matched_stems) - len(folder_info.excluded_only_stems)

    if sampling_entry is None:
        return usable

    count = sampling_entry.count
    if isinstance(count, str) and count.lower() == "all":
        return usable

    requested = int(count)
    return min(requested, usable)


def run_audit(recipe: DatasetRecipe) -> AuditPlan:
    input_path = Path(recipe.input_dir)
    images_dir = input_path / "images"
    labels_dir = input_path / "labels"

    plan = AuditPlan()

    sub_folders = sorted(
        d.name for d in images_dir.iterdir() if d.is_dir()
    )

    for folder_name in sub_folders:
        info = _scan_folder(images_dir, labels_dir, folder_name, recipe)
        plan.folders[folder_name] = info

        sampling_entry = recipe.sampling.get(folder_name)
        selected = _compute_selected_count(info, sampling_entry)
        plan.selected_per_folder[folder_name] = selected
        plan.total_selected += selected
        plan.total_excluded += len(info.excluded_only_stems)

    total_empty = sum(len(info.empty_label_stems) for info in plan.folders.values())
    plan.total_empty = total_empty
    plan.total_background = min(recipe.background.count, total_empty)

    for folder_name, info in plan.folders.items():
        selected = plan.selected_per_folder[folder_name]
        usable = len(info.matched_stems) - len(info.excluded_only_stems) - len(info.empty_label_stems)
        if usable == 0:
            continue
        ratio = selected / usable if usable > 0 else 0.0

        for orig_cid, count in info.class_counts.items():
            plan.original_class_counts[orig_cid] += int(count * ratio)
            if orig_cid in recipe.class_mapping:
                new_cid = recipe.class_mapping[orig_cid]
                plan.new_class_counts[new_cid] += int(count * ratio)

    return plan


def build_audit_report(plan: AuditPlan, recipe: DatasetRecipe) -> str:
    lines: List[str] = []
    w = lines.append

    w("")
    w("=" * 72)
    w(f"  DATASET ARCHITECT — AUDIT PLAN")
    w(f"  Project: {recipe.project_name}")
    w("=" * 72)

    header = f"{'Folder':<35} {'Source':>7} {'Excl.':>6} {'Empty':>6} {'Select':>7} {'Method':<15}"
    w("")
    w(header)
    w("-" * len(header))

    for folder_name in sorted(plan.folders.keys()):
        info = plan.folders[folder_name]
        selected = plan.selected_per_folder[folder_name]
        sampling_entry = recipe.sampling.get(folder_name)
        method = sampling_entry.method if sampling_entry else "all"

        source = len(info.matched_stems)
        excluded = len(info.excluded_only_stems)
        empty = len(info.empty_label_stems)

        w(f"{folder_name:<35} {source:>7} {excluded:>6} {empty:>6} {selected:>7} {method:<15}")

    w("-" * len(header))
    total_source = sum(len(i.matched_stems) for i in plan.folders.values())
    total_empty = plan.total_empty
    w(f"{'TOTAL':<35} {total_source:>7} {plan.total_excluded:>6} {total_empty:>6} {plan.total_selected:>7}")

    w("")
    bg_method = recipe.background.method
    w(f"  Background frames: {plan.total_background} / {total_empty} available (method: {bg_method})")
    w(f"  Grand total (selected + background): {plan.total_selected + plan.total_background}")

    w("")
    split_info = []
    total = plan.total_selected + plan.total_background
    for split_name, ratio in recipe.split_ratios.items():
        n = int(total * ratio)
        split_info.append(f"{split_name}={n}")
    w(f"  Split estimate: {', '.join(split_info)}")
    w("=" * 72)
    w("")

    return "\n".join(lines)


def print_audit_report(plan: AuditPlan, recipe: DatasetRecipe) -> str:
    report = build_audit_report(plan, recipe)
    print(report)
    return report


def build_final_report(
    plan: AuditPlan,
    selection: Any,
    recipe: DatasetRecipe,
) -> str:
    from .selection import SelectionResult

    sel: SelectionResult = selection
    labels_dir = Path(recipe.input_dir) / "labels"
    exclude_set = set(recipe.exclude_classes)

    all_orig_cids = sorted(
        cid for cid in recipe.original_classes.keys() if cid not in exclude_set
    )

    bg_per_folder: Dict[str, int] = defaultdict(int)
    for f in sel.background_files:
        bg_per_folder[f.folder] += 1

    labeled_per_folder: Dict[str, int] = defaultdict(int)
    for f in sel.files:
        labeled_per_folder[f.folder] += 1

    folder_class_counts: Dict[str, Dict[int, int]] = {}
    total_class_counts: Dict[int, int] = defaultdict(int)

    for folder_name in sorted(plan.folders.keys()):
        folder_class_counts[folder_name] = defaultdict(int)

    for f in sel.files:
        label_path = labels_dir / f.folder / f"{f.stem}.txt"
        class_ids = _parse_label_file(label_path)
        for cid in class_ids:
            if cid not in exclude_set:
                folder_class_counts[f.folder][cid] += 1
                total_class_counts[cid] += 1

    lines: List[str] = []
    w = lines.append

    w("")
    w("=" * 100)
    w(f"  DATASET ARCHITECT — FINAL REPORT")
    w(f"  Project: {recipe.project_name}")
    w("=" * 100)

    cls_headers = "".join(f" {f'[{c}]':>5}" for c in all_orig_cids)
    header = (
        f"{'Folder':<35} {'Source':>6} {'Excl':>5} {'Empty':>5} "
        f"{'BgSel':>5} {'Select':>6} {'Meth':<6}"
        f"{cls_headers}"
    )
    w("")
    w(header)
    w("-" * len(header))

    total_source = 0
    total_excl = 0
    total_empty = 0
    total_bgsel = 0
    total_select = 0

    for folder_name in sorted(plan.folders.keys()):
        info = plan.folders[folder_name]
        sampling_entry = recipe.sampling.get(folder_name)
        method = (sampling_entry.method if sampling_entry else "all")[:6]

        source = len(info.matched_stems)
        excluded = len(info.excluded_only_stems)
        empty = len(info.empty_label_stems)
        bgsel = bg_per_folder.get(folder_name, 0)
        labeled = labeled_per_folder.get(folder_name, 0)
        select = labeled + bgsel

        total_source += source
        total_excl += excluded
        total_empty += empty
        total_bgsel += bgsel
        total_select += select

        cls_vals = "".join(
            f" {folder_class_counts[folder_name].get(c, 0):>5}"
            for c in all_orig_cids
        )
        w(
            f"{folder_name:<35} {source:>6} {excluded:>5} {empty:>5} "
            f"{bgsel:>5} {select:>6} {method:<6}"
            f"{cls_vals}"
        )

    w("-" * len(header))
    total_cls = "".join(f" {total_class_counts.get(c, 0):>5}" for c in all_orig_cids)
    w(
        f"{'TOTAL':<35} {total_source:>6} {total_excl:>5} {total_empty:>5} "
        f"{total_bgsel:>5} {total_select:>6} {'':6}"
        f"{total_cls}"
    )

    w("")
    bg_method = recipe.background.method
    dropped_bg = plan.total_empty - total_bgsel
    w(f"  Background: {total_bgsel} selected / {plan.total_empty} available, "
      f"{dropped_bg} dropped (method: {bg_method})")
    w(f"  Grand total: {total_select} ({total_select - total_bgsel} labeled + {total_bgsel} background)")

    w("")
    w("  Class legend:")
    for cid in all_orig_cids:
        name = recipe.original_classes.get(cid, str(cid))
        w(f"    [{cid}] {name}")

    w("")
    w("  New class distribution:")
    new_class_counts: Dict[int, int] = defaultdict(int)
    for orig_cid, count in total_class_counts.items():
        if orig_cid in recipe.class_mapping:
            new_class_counts[recipe.class_mapping[orig_cid]] += count
    for new_cid in sorted(new_class_counts.keys()):
        name = recipe.new_classes.get(new_cid, str(new_cid))
        w(f"    [{new_cid}] {name}: {new_class_counts[new_cid]}")

    w("")
    split_counts: Dict[str, int] = defaultdict(int)
    for f in sel.all_files():
        split_counts[f.split] += 1
    split_info = ", ".join(f"{s}={split_counts.get(s, 0)}" for s in sorted(recipe.split_ratios.keys()))
    w(f"  Splits: {split_info}")
    w("=" * 100)
    w("")

    return "\n".join(lines)


def print_final_report(
    plan: AuditPlan,
    selection: Any,
    recipe: DatasetRecipe,
) -> str:
    report = build_final_report(plan, selection, recipe)
    print(report)
    return report
