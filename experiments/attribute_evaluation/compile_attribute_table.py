#!/usr/bin/env python3
"""Compile best/worst rebuttal performance tables by attribute category.

This script scans rebuttal metric folders (pickle files), extracts ROC-AUC values,
and generates:
1) Per-condition summary (e.g., straight, left90, smile)
2) Per-category best/worst summary (pose / illumination / expression)

It is designed to work even if result files live outside this repository
(directories of per-attribute result pickles).
"""

from __future__ import annotations

import argparse
import csv
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_RESULT_DIRS = [
    REPO_ROOT / "experiments" / "attribute_evaluation" / "results",
]

DEFAULT_EVAL_DIRS = [
    REPO_ROOT / "data" / "file_lists" / "evaluations" / "flatface5_rebuttal",
    REPO_ROOT / "data" / "file_lists" / "evaluations" / "flatface6_rebuttal",
]

ATTRIBUTE_GROUPS = {
    "pose": {"straight", "left90", "downleft", "right90", "up", "down"},
    "illumination": {"indoorfront", "indoorbest", "outside", "outside2"},
    "expression": {"smile", "wink"},
}

# Broader wishlist for analysis completeness. Any names not found in prepared
# subset files are reported in a separate missing-attributes report.
EXPECTED_BY_CATEGORY = {
    "expression": ["smile", "sad", "surprised", "wink", "sunglasses"],
    "pose": ["straight", "left90", "right90", "up", "down", "downleft"],
    "illumination": ["indoorfront", "indoorbest", "outside", "outside2"],
}


@dataclass
class ModelRun:
    subset: str
    result_root: Path
    model_name: str
    auc: float


@dataclass
class SubsetSummary:
    subset: str
    category: str
    model_count: int
    mean_auc: float
    best_auc: float
    best_model: str
    worst_auc: float
    worst_model: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result-dir",
        action="append",
        type=Path,
        default=[],
        help=(
            "Result root containing per-subset folders with .pkl files "
            "(can be passed multiple times)."
        ),
    )
    parser.add_argument(
        "--eval-dir",
        action="append",
        type=Path,
        default=[],
        help=(
            "Subset txt root (e.g., filenames/evaluations/flatface5_rebuttal). "
            "Used to discover available subsets. Can be passed multiple times."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "experiments" / "attribute_evaluation" / "reports",
        help="Where CSV/Markdown summaries are written.",
    )
    return parser.parse_args()


def discover_subsets(eval_dirs: list[Path]) -> list[str]:
    subsets: set[str] = set()
    for eval_dir in eval_dirs:
        if not eval_dir.exists():
            continue
        for txt_file in eval_dir.glob("*.txt"):
            subsets.add(txt_file.stem)
    return sorted(subsets)


def infer_category(subset: str) -> str:
    for category, names in ATTRIBUTE_GROUPS.items():
        if subset in names:
            return category
    return "other"


def extract_auc_values(payload: Any) -> list[float]:
    """Recursively collect roc_auc values from diverse pickle structures."""
    aucs: list[float] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if "roc_auc" in node:
                try:
                    val = float(node["roc_auc"])
                    if math.isfinite(val):
                        aucs.append(val)
                except (TypeError, ValueError):
                    pass
            for value in node.values():
                walk(value)
        elif isinstance(node, (list, tuple)):
            for item in node:
                walk(item)

    walk(payload)
    return aucs


def load_model_runs(result_dirs: list[Path], subsets: list[str]) -> list[ModelRun]:
    runs: list[ModelRun] = []
    for result_dir in result_dirs:
        if not result_dir.exists():
            continue

        for subset in subsets:
            subset_dir = result_dir / subset
            if not subset_dir.exists():
                continue

            for pkl_file in sorted(subset_dir.glob("*.pkl")):
                try:
                    with pkl_file.open("rb") as f:
                        payload = pickle.load(f)
                except Exception as exc:  # noqa: BLE001
                    print(f"[WARN] Could not read {pkl_file}: {exc}")
                    continue

                aucs = extract_auc_values(payload)
                if not aucs:
                    print(f"[WARN] No roc_auc found in {pkl_file}")
                    continue

                runs.append(
                    ModelRun(
                        subset=subset,
                        result_root=result_dir,
                        model_name=pkl_file.stem,
                        auc=mean(aucs),
                    )
                )
    return runs


def summarize_subsets(runs: list[ModelRun]) -> list[SubsetSummary]:
    by_subset: dict[str, list[ModelRun]] = {}
    for run in runs:
        by_subset.setdefault(run.subset, []).append(run)

    summaries: list[SubsetSummary] = []
    for subset, subset_runs in sorted(by_subset.items()):
        subset_runs_sorted = sorted(subset_runs, key=lambda x: x.auc)
        best = subset_runs_sorted[-1]
        worst = subset_runs_sorted[0]
        summaries.append(
            SubsetSummary(
                subset=subset,
                category=infer_category(subset),
                model_count=len(subset_runs),
                mean_auc=mean([r.auc for r in subset_runs]),
                best_auc=best.auc,
                best_model=best.model_name,
                worst_auc=worst.auc,
                worst_model=worst.model_name,
            )
        )
    return summaries


def write_condition_csv(path: Path, summaries: list[SubsetSummary]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "subset",
                "category",
                "model_count",
                "mean_auc",
                "best_auc",
                "best_model",
                "worst_auc",
                "worst_model",
            ]
        )
        for s in summaries:
            writer.writerow(
                [
                    s.subset,
                    s.category,
                    s.model_count,
                    f"{s.mean_auc:.6f}",
                    f"{s.best_auc:.6f}",
                    s.best_model,
                    f"{s.worst_auc:.6f}",
                    s.worst_model,
                ]
            )


def build_category_rows(summaries: list[SubsetSummary]) -> list[list[str]]:
    rows: list[list[str]] = []
    by_category: dict[str, list[SubsetSummary]] = {}
    for s in summaries:
        by_category.setdefault(s.category, []).append(s)

    for category, values in sorted(by_category.items()):
        if category == "other":
            continue

        # Compare condition-level performance by each condition's best model.
        sorted_values = sorted(values, key=lambda x: x.best_auc)
        worst = sorted_values[0]
        best = sorted_values[-1]

        rows.append(
            [
                category,
                best.subset,
                f"{best.best_auc:.6f}",
                best.best_model,
                worst.subset,
                f"{worst.best_auc:.6f}",
                worst.best_model,
            ]
        )
    return rows


def build_category_rankings(summaries: list[SubsetSummary]) -> dict[str, list[SubsetSummary]]:
    rankings: dict[str, list[SubsetSummary]] = {}
    by_category: dict[str, list[SubsetSummary]] = {}
    for s in summaries:
        by_category.setdefault(s.category, []).append(s)

    for category, values in by_category.items():
        if category == "other":
            continue
        rankings[category] = sorted(values, key=lambda x: x.best_auc, reverse=True)
    return rankings


def write_rankings_csv(path: Path, rankings: dict[str, list[SubsetSummary]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "rank", "subset", "best_auc", "best_model", "model_count"])
        for category in sorted(rankings.keys()):
            for idx, summary in enumerate(rankings[category], start=1):
                writer.writerow(
                    [
                        category,
                        idx,
                        summary.subset,
                        f"{summary.best_auc:.6f}",
                        summary.best_model,
                        summary.model_count,
                    ]
                )


def write_rankings_markdown(path: Path, rankings: dict[str, list[SubsetSummary]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for category in sorted(rankings.keys()):
            f.write(f"## {category.capitalize()}\n\n")
            f.write("| Rank | Condition | Best AUC | Best Model | Model Count |\n")
            f.write("|---:|---|---:|---|---:|\n")
            for idx, summary in enumerate(rankings[category], start=1):
                f.write(
                    f"| {idx} | {summary.subset} | {summary.best_auc:.6f} | "
                    f"{summary.best_model} | {summary.model_count} |\n"
                )
            f.write("\n")


def write_missing_attribute_report(path: Path, summaries: list[SubsetSummary]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    available_by_category: dict[str, set[str]] = {}
    for s in summaries:
        available_by_category.setdefault(s.category, set()).add(s.subset)

    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "attribute", "status"])
        for category in sorted(EXPECTED_BY_CATEGORY.keys()):
            available = available_by_category.get(category, set())
            for attr in EXPECTED_BY_CATEGORY[category]:
                status = "available" if attr in available else "missing_not_prepared"
                writer.writerow([category, attr, status])


def write_category_csv(path: Path, rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "category",
                "best_condition",
                "best_auc",
                "best_model",
                "worst_condition",
                "worst_auc",
                "worst_model",
            ]
        )
        writer.writerows(rows)


def write_category_markdown(path: Path, rows: list[list[str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "| Category | Best Condition | Best AUC | Best Model | "
        "Worst Condition | Worst AUC | Worst Model |\n"
        "|---|---|---:|---|---|---:|---|\n"
    )
    lines = [
        f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {r[5]} | {r[6]} |"
        for r in rows
    ]
    with path.open("w") as f:
        f.write(header)
        f.write("\n".join(lines))
        f.write("\n")


def main() -> int:
    args = parse_args()
    result_dirs = args.result_dir or DEFAULT_RESULT_DIRS
    eval_dirs = args.eval_dir or DEFAULT_EVAL_DIRS

    subsets = discover_subsets(eval_dirs)
    if not subsets:
        print("[ERROR] No subset .txt files found in eval directories.")
        print("Checked:")
        for p in eval_dirs:
            print(f"  - {p}")
        return 1

    print(f"[INFO] Discovered {len(subsets)} subset(s): {', '.join(subsets)}")

    runs = load_model_runs(result_dirs, subsets)
    if not runs:
        print("[WARN] No readable .pkl metrics found for discovered subsets.")
        print("Result directories checked:")
        for p in result_dirs:
            print(f"  - {p}")
        print("[INFO] Subset inventory exists, but performance table needs metric .pkl files.")
        return 0

    summaries = summarize_subsets(runs)
    category_rows = build_category_rows(summaries)
    rankings = build_category_rankings(summaries)

    condition_csv = args.output_dir / "attribute_condition_auc.csv"
    category_csv = args.output_dir / "attribute_category_best_worst.csv"
    category_md = args.output_dir / "attribute_category_best_worst.md"
    ranking_csv = args.output_dir / "attribute_category_ranked_best_to_worst.csv"
    ranking_md = args.output_dir / "attribute_category_ranked_best_to_worst.md"
    missing_csv = args.output_dir / "attribute_missing_status.csv"

    write_condition_csv(condition_csv, summaries)
    write_category_csv(category_csv, category_rows)
    write_category_markdown(category_md, category_rows)
    write_rankings_csv(ranking_csv, rankings)
    write_rankings_markdown(ranking_md, rankings)
    write_missing_attribute_report(missing_csv, summaries)

    print("[OK] Wrote reports:")
    print(f"  - {condition_csv}")
    print(f"  - {category_csv}")
    print(f"  - {category_md}")
    print(f"  - {ranking_csv}")
    print(f"  - {ranking_md}")
    print(f"  - {missing_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
