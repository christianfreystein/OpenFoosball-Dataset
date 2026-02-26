from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .audit import AuditPlan, FolderInfo, _parse_label_file
from .config import DatasetRecipe, SamplingEntry


@dataclass
class SelectedFile:
    folder: str
    stem: str
    split: str  # "train", "val", or "test"


@dataclass
class SelectionResult:
    files: List[SelectedFile] = field(default_factory=list)
    background_files: List[SelectedFile] = field(default_factory=list)

    def all_files(self) -> List[SelectedFile]:
        return self.files + self.background_files

    def by_split(self, split_name: str) -> List[SelectedFile]:
        return [f for f in self.all_files() if f.split == split_name]


def _sample_stems(
    stems: List[str],
    count: int,
    method: str,
    seed: int,
    folder_info: FolderInfo,
    recipe: DatasetRecipe,
) -> List[str]:
    if count >= len(stems):
        return list(stems)

    if method == "strided":
        step = max(1, len(stems) // count)
        selected = stems[::step][:count]
        return selected

    elif method == "random":
        rng = random.Random(seed)
        return rng.sample(stems, count)

    elif method == "class-balanced":
        return _class_balanced_sample(stems, count, seed, folder_info, recipe)

    else:
        rng = random.Random(seed)
        return rng.sample(stems, count)


def _class_balanced_sample(
    stems: List[str],
    count: int,
    seed: int,
    folder_info: FolderInfo,
    recipe: DatasetRecipe,
) -> List[str]:
    labels_dir = Path(recipe.input_dir) / "labels" / folder_info.folder_name
    exclude_set = set(recipe.exclude_classes)

    stem_to_classes: Dict[str, List[int]] = {}
    class_to_stems: Dict[int, List[str]] = defaultdict(list)

    for stem in stems:
        label_path = labels_dir / f"{stem}.txt"
        class_ids = _parse_label_file(label_path)
        valid_ids = [cid for cid in class_ids if cid not in exclude_set]
        stem_to_classes[stem] = valid_ids
        for cid in set(valid_ids):
            class_to_stems[cid].append(stem)

    if not class_to_stems:
        rng = random.Random(seed)
        return rng.sample(stems, min(count, len(stems)))

    class_counts = {cid: len(s) for cid, s in class_to_stems.items()}
    total_annotations = sum(class_counts.values())
    inv_freq = {cid: total_annotations / max(1, c) for cid, c in class_counts.items()}

    stem_weights: Dict[str, float] = defaultdict(float)
    for stem in stems:
        for cid in set(stem_to_classes.get(stem, [])):
            stem_weights[stem] += inv_freq.get(cid, 1.0)

    rng = random.Random(seed)
    weighted_stems = list(stem_weights.keys())
    weights = [stem_weights[s] for s in weighted_stems]

    selected: List[str] = []
    selected_set = set()

    while len(selected) < count and weighted_stems:
        picks = rng.choices(weighted_stems, weights=weights, k=1)
        pick = picks[0]
        if pick not in selected_set:
            selected.append(pick)
            selected_set.add(pick)
            idx = weighted_stems.index(pick)
            weighted_stems.pop(idx)
            weights.pop(idx)

    return selected


def _get_usable_stems(folder_info: FolderInfo) -> List[str]:
    excluded_set = set(folder_info.excluded_only_stems)
    empty_set = set(folder_info.empty_label_stems)
    return [s for s in folder_info.matched_stems if s not in excluded_set and s not in empty_set]


def _get_background_stems(folder_info: FolderInfo) -> List[str]:
    return list(folder_info.empty_label_stems)


def _sample_background(
    all_background: List[Tuple[str, str]],
    count: int,
    method: str,
    seed: int,
) -> List[Tuple[str, str]]:
    if count <= 0 or not all_background:
        return []

    count = min(count, len(all_background))

    if method == "random":
        rng = random.Random(seed)
        return rng.sample(all_background, count)

    elif method == "strided":
        step = max(1, len(all_background) // count)
        return all_background[::step][:count]

    elif method == "class-balanced":
        return _background_class_balanced(all_background, count, seed)

    else:
        rng = random.Random(seed)
        return rng.sample(all_background, count)


def _background_class_balanced(
    all_background: List[Tuple[str, str]],
    count: int,
    seed: int,
) -> List[Tuple[str, str]]:
    by_folder: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for folder, stem in all_background:
        by_folder[folder].append((folder, stem))

    n_folders = len(by_folder)
    if n_folders == 0:
        return []

    per_folder = max(1, count // n_folders)
    rng = random.Random(seed)

    selected: List[Tuple[str, str]] = []
    for folder_name in sorted(by_folder.keys()):
        available = by_folder[folder_name]
        take = min(per_folder, len(available))
        selected.extend(rng.sample(available, take))

    if len(selected) < count:
        remaining_pool = [item for item in all_background if item not in set(selected)]
        if remaining_pool:
            extra = min(count - len(selected), len(remaining_pool))
            selected.extend(rng.sample(remaining_pool, extra))

    return selected[:count]


def _assign_splits(
    items: List[Tuple[str, str]],
    split_ratios: Dict[str, float],
    seed: int,
) -> List[Tuple[str, str, str]]:
    rng = random.Random(seed)
    shuffled = list(items)
    rng.shuffle(shuffled)

    splits = sorted(split_ratios.keys())
    boundaries: List[Tuple[str, int]] = []
    n = len(shuffled)
    running = 0
    for i, split_name in enumerate(splits):
        if i == len(splits) - 1:
            count = n - running
        else:
            count = int(n * split_ratios[split_name])
        boundaries.append((split_name, count))
        running += count

    result = []
    idx = 0
    for split_name, count in boundaries:
        for _ in range(count):
            if idx < len(shuffled):
                folder, stem = shuffled[idx]
                result.append((folder, stem, split_name))
                idx += 1

    return result


def run_selection(recipe: DatasetRecipe, plan: AuditPlan) -> SelectionResult:
    result = SelectionResult()

    all_selected: List[Tuple[str, str]] = []
    all_background: List[Tuple[str, str]] = []

    for folder_name in sorted(plan.folders.keys()):
        info = plan.folders[folder_name]
        target_count = plan.selected_per_folder[folder_name]

        usable = _get_usable_stems(info)
        sampling_entry = recipe.sampling.get(folder_name)
        method = sampling_entry.method if sampling_entry else "random"

        selected_stems = _sample_stems(
            stems=usable,
            count=target_count,
            method=method,
            seed=recipe.seed,
            folder_info=info,
            recipe=recipe,
        )

        for stem in selected_stems:
            all_selected.append((folder_name, stem))

        background_stems = _get_background_stems(info)
        for stem in background_stems:
            all_background.append((folder_name, stem))

    sampled_bg = _sample_background(
        all_background=all_background,
        count=plan.total_background,
        method=recipe.background.method,
        seed=recipe.seed,
    )

    assigned = _assign_splits(all_selected, recipe.split_ratios, recipe.seed)
    for folder, stem, split_name in assigned:
        result.files.append(SelectedFile(folder=folder, stem=stem, split=split_name))

    bg_assigned = _assign_splits(sampled_bg, recipe.split_ratios, recipe.seed + 1)
    for folder, stem, split_name in bg_assigned:
        result.background_files.append(SelectedFile(folder=folder, stem=stem, split=split_name))

    return result


def load_selection_from_split_file(split_file_path: str) -> SelectionResult:
    path = Path(split_file_path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    result = SelectionResult()
    for entry in data.get("files", []):
        result.files.append(SelectedFile(
            folder=entry["folder"],
            stem=entry["stem"],
            split=entry["split"],
        ))
    for entry in data.get("background_files", []):
        result.background_files.append(SelectedFile(
            folder=entry["folder"],
            stem=entry["stem"],
            split=entry["split"],
        ))
    return result


def save_split_json(selection: SelectionResult, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "files": [
            {"folder": f.folder, "stem": f.stem, "split": f.split}
            for f in selection.files
        ],
        "background_files": [
            {"folder": f.folder, "stem": f.stem, "split": f.split}
            for f in selection.background_files
        ],
    }

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def print_selection_summary(selection: SelectionResult, recipe: DatasetRecipe) -> None:
    print()
    print("=" * 50)
    print("  SELECTION SUMMARY")
    print("=" * 50)

    for split_name in sorted(recipe.split_ratios.keys()):
        content = selection.by_split(split_name)
        bg = sum(1 for f in selection.background_files if f.split == split_name)
        non_bg = len(content) - bg
        print(f"  {split_name}: {non_bg} frames + {bg} background = {len(content)} total")

    total = len(selection.all_files())
    print(f"  TOTAL: {total}")
    print("=" * 50)
    print()
