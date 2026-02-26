from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from foosball.dataset.audit import print_audit_report, print_final_report, run_audit
from foosball.dataset.config import load_recipe
from foosball.dataset.export import run_export
from foosball.dataset.geometry import run_geometry
from foosball.dataset.selection import (
    load_selection_from_split_file,
    print_selection_summary,
    run_selection,
    save_split_json,
)


DEFAULT_CONFIG = str(Path(__file__).resolve().parent.parent / "configs" / "dataset" / "Balls-Dataset.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DatasetArchitect — Build a curated YOLO training dataset from a recipe YAML."
    )
    parser.add_argument(
        "-c", "--config",
        type=str,
        default=DEFAULT_CONFIG,
        help=f"Path to the dataset recipe YAML file. Default: {DEFAULT_CONFIG}",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only run the audit stage (no files are written).",
    )
    args = parser.parse_args()

    recipe_path = args.config

    print(f"Loading recipe from: {recipe_path}")
    recipe = load_recipe(recipe_path)
    print(f"Project: {recipe.project_name}")
    print(f"Input:   {recipe.input_dir}")
    print(f"Output:  {recipe.output_dir}")

    # --- Stage 1: Audit ---
    print("\n[Stage 1/4] Auditing raw dataset...")
    plan = run_audit(recipe)
    report = print_audit_report(plan, recipe)

    if args.dry_run:
        print("Dry run complete. No files were written.")
        return

    # --- Stage 2: Selection ---
    print("[Stage 2/4] Selecting frames...")
    if recipe.split_file:
        print(f"  Loading existing split from: {recipe.split_file}")
        selection = load_selection_from_split_file(recipe.split_file)
    else:
        selection = run_selection(recipe, plan)

    split_json_path = str(Path(recipe.output_dir) / "split.json")
    save_split_json(selection, split_json_path)
    print(f"  Split saved to: {split_json_path}")
    print_selection_summary(selection, recipe)

    final_report = print_final_report(plan, selection, recipe)

    # --- Stage 3: Geometry ---
    print("[Stage 3/4] Processing images (crop, transform, resize)...")
    run_geometry(recipe, selection)

    # --- Stage 4: Export ---
    print("[Stage 4/4] Writing output config files...")
    run_export(recipe, selection, recipe_path, report_text=final_report)

    print()
    print("=" * 50)
    print("  DatasetArchitect — DONE")
    print(f"  Output: {recipe.output_dir}")
    print("=" * 50)


if __name__ == "__main__":
    main()
