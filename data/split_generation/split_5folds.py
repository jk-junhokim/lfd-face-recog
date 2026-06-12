#!/usr/bin/env python3
"""Split a verification pair file into K non-overlapping folds.

Replaces split_prototype1_complete_5folds.ipynb. Positive and negative pairs
are separated, shuffled with a fixed seed, and distributed evenly across the
folds; each fold file carries the standard '#<num_positive>' header.

Usage:
    python data/split_generation/split_5folds.py \
        --source data/file_lists/evaluations/prototype1/complete.txt \
        --out-dir data/file_lists/evaluations/prototype1_5folds/complete \
        --num-folds 5
"""

import os
import random
import argparse
from collections import Counter


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="Pair file to split.")
    parser.add_argument("--out-dir", required=True, help="Directory for fold_<k>.txt files.")
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    pos_pairs, neg_pairs = [], []
    with open(args.source) as f:
        for line in f:
            line = line.rstrip()
            if not line or line.startswith("#"):
                continue
            subj1, subj2 = (p.split("/")[0] for p in line.split(" ")[:2])
            (pos_pairs if subj1 == subj2 else neg_pairs).append(line)

    print(f"Positive pairs : {len(pos_pairs)}")
    print(f"Negative pairs : {len(neg_pairs)}")
    assert len(pos_pairs) % args.num_folds == 0, "Positive pairs not evenly divisible"
    assert len(neg_pairs) % args.num_folds == 0, "Negative pairs not evenly divisible"

    random.seed(args.seed)
    random.shuffle(pos_pairs)
    random.shuffle(neg_pairs)

    fold_pos = len(pos_pairs) // args.num_folds
    fold_neg = len(neg_pairs) // args.num_folds
    print(f"Pairs per fold : {fold_pos} positive + {fold_neg} negative")

    for k in range(args.num_folds):
        fold_all = (pos_pairs[k * fold_pos:(k + 1) * fold_pos] +
                    neg_pairs[k * fold_neg:(k + 1) * fold_neg])
        random.shuffle(fold_all)

        out_path = os.path.join(args.out_dir, f"fold_{k + 1}.txt")
        with open(out_path, "w") as f:
            f.write(f"#{fold_pos}\n")
            for pair in fold_all:
                f.write(pair + "\n")
        print(f"Wrote fold {k + 1} -> {out_path} ({len(fold_all)} pairs)")

    # Sanity check: no pair may appear in more than one fold.
    all_written = []
    for k in range(args.num_folds):
        with open(os.path.join(args.out_dir, f"fold_{k + 1}.txt")) as f:
            all_written.extend(
                line.rstrip() for line in f
                if line.rstrip() and not line.startswith("#"))

    duplicates = {p: c for p, c in Counter(all_written).items() if c > 1}
    assert not duplicates, f"Found duplicate pairs: {duplicates}"
    print(f"Sanity check PASSED — {len(all_written)} pairs, all folds non-overlapping.")


if __name__ == "__main__":
    main()
