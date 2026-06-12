#!/usr/bin/env python3
"""Generate rebuttal evaluation pair txt files from attribute measurement-ID lists.

Usage:
python generate_attribute_eval_sets.py \
    --id-map experiments/attribute_evaluation/attribute_id_map_template.json \
    --output-dir data/file_lists/evaluations/flatface5_rebuttal
"""

from __future__ import annotations

import argparse
import json
import random
from itertools import combinations
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--id-map",
        type=Path,
        default=REPO_ROOT / "experiments" / "attribute_evaluation" / "attribute_id_map_template.json",
        help="JSON map of attribute -> measurement IDs",
    )
    parser.add_argument(
        "--annots",
        type=Path,
        default=REPO_ROOT / "data" / "file_lists" / "flatface_fullAnnots" / "flatface104ids_annots.txt",
        help="Annotation validity file",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "file_lists" / "evaluations" / "flatface5_rebuttal",
        help="Where to write per-attribute txt files",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--max-positive", type=int, default=150, help="Max positive ID-pairs to sample")
    return parser.parse_args()


def load_valid_annots(path: Path) -> dict[str, bool]:
    valid: dict[str, bool] = {}
    with path.open("r") as f:
        for line in f:
            parts = line.strip().split(",")
            image_path = parts[0].lstrip("/")
            is_valid = float(parts[1]) == 1.0
            valid[image_path] = is_valid
    return valid


def all_subjects() -> list[str]:
    # Matches split_flatface_prototype1_detect.ipynb test_data subjects.
    return [str(x) for x in range(31, 75)]


def make_pairs_for_measurement_ids(
    meas_ids: list[int],
    valid_annots: dict[str, bool],
    rng: random.Random,
    max_positive: int,
) -> list[str]:
    if len(meas_ids) < 2:
        return []

    id_pairs = list(combinations(meas_ids, 2))
    pos_target = min(len(id_pairs), max_positive)
    sampled_pos = rng.sample(id_pairs, pos_target)
    sampled_neg = rng.sample(id_pairs, pos_target)

    subjects = all_subjects()
    pos_pairs: list[str] = []
    for subject in subjects:
        for id1, id2 in sampled_pos:
            p1 = f"{subject}/meas_{id1}.png"
            p2 = f"{subject}/meas_{id2}.png"
            if valid_annots.get(p1, False) and valid_annots.get(p2, False):
                pos_pairs.append(f"{p1} {p2}")

    neg_pairs: list[str] = []
    for i, subject in enumerate(subjects):
        for next_subject in subjects[i + 1 :]:
            for id1, id2 in sampled_neg:
                p1 = f"{subject}/meas_{id1}.png"
                p2 = f"{next_subject}/meas_{id2}.png"
                if valid_annots.get(p1, False) and valid_annots.get(p2, False):
                    neg_pairs.append(f"{p1} {p2}")

    if not pos_pairs or not neg_pairs:
        return []

    pair_count = min(len(pos_pairs), len(neg_pairs))
    pos_sample = rng.sample(pos_pairs, pair_count)
    neg_sample = rng.sample(neg_pairs, pair_count)
    out = pos_sample + neg_sample
    rng.shuffle(out)
    return out


def write_pair_file(path: Path, pairs: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    positive_count = len(pairs) // 2
    with path.open("w") as f:
        f.write(f"#{positive_count}\n")
        for line in pairs:
            f.write(line + "\n")


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)

    with args.id_map.open("r") as f:
        payload = json.load(f)

    valid_annots = load_valid_annots(args.annots)

    generated = 0
    skipped = 0
    for category, attrs in payload.items():
        for attr_name, ids in attrs.items():
            ids = [int(x) for x in ids]
            if len(ids) < 2:
                print(f"[SKIP] {category}/{attr_name}: need at least 2 measurement IDs")
                skipped += 1
                continue

            pairs = make_pairs_for_measurement_ids(ids, valid_annots, rng, args.max_positive)
            if not pairs:
                print(f"[SKIP] {category}/{attr_name}: no valid pairs generated")
                skipped += 1
                continue

            out_file = args.output_dir / f"{attr_name}.txt"
            write_pair_file(out_file, pairs)
            print(f"[OK] wrote {out_file} with {len(pairs)} pairs")
            generated += 1

    print(f"[DONE] generated={generated}, skipped={skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
