#!/usr/bin/env python3
"""Generate verification pair files for FlatFace-style evaluation sets.

Replaces the pair-generation halves of the split_* notebooks. Builds positive
(same subject) and negative (cross subject) pairs over a chosen capture-index
category, balances them, and writes the pair file consumed by the
verification evaluations:

    #<num_positive_pairs>
    <subj>/meas_<i>.png <subj>/meas_<j>.png
    ...

Capture-index categories follow the released 188-captures-per-subject session
layout (indices 1-144 indoor, 145-188 outdoor, 81-96 hard indoor):

    complete, indoor, outdoor, easy, hard, outdoor_sit, outdoor_stand

The released pair files under data/file_lists/evaluations/ are the canonical
evaluation sets used in the paper; regenerating with a different seed yields
different (statistically equivalent) pairs.

Usage:
    python data/split_generation/generate_verification_pairs.py \
        --category hard \
        --test-subjects 31-74 \
        --output data/file_lists/evaluations/prototype1/hard.txt
"""

import os
import argparse
import random
from pathlib import Path

import numpy as np

# Session layout: 188 captures per subject.
INDOOR_ALL = list(range(1, 145))
INDOOR_HARD = list(range(81, 97))
OUTDOOR_ALL = list(range(145, 189))
CATEGORIES = {
    "complete": list(range(1, 189)),
    "indoor": INDOOR_ALL,
    "outdoor": OUTDOOR_ALL,
    "outdoor_sit": list(range(145, 161)) + list(range(167, 183)),
    "outdoor_stand": list(range(161, 167)) + list(range(183, 189)),
    "easy": sorted(set(INDOOR_ALL) - set(INDOOR_HARD)),
    "hard": INDOOR_HARD + OUTDOOR_ALL,
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--category", choices=sorted(CATEGORIES), default=None,
                        help="Capture-index category from the 188-capture session layout.")
    parser.add_argument("--indices", default=None,
                        help="Explicit capture indices instead of --category, "
                             "e.g. '1-80,97-144' or '17,18,19'.")
    parser.add_argument("--test-subjects", required=True,
                        help="Subject ids forming the evaluation identity set, e.g. '31-74'.")
    parser.add_argument("--output", required=True, help="Pair file to write.")
    parser.add_argument("--num-index-pairs", type=int, default=114,
                        help="Number of capture-index pairs sampled for pos/neg construction.")
    parser.add_argument("--prefix", default="meas",
                        help="Filename prefix used in pair entries (kept as 'meas'; evaluation "
                             "code remaps to recon_/webcam_ as needed).")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def parse_int_list(spec):
    out = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            lo, hi = token.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(token))
    return out


def main():
    args = parse_args()
    if (args.category is None) == (args.indices is None):
        raise SystemExit("Specify exactly one of --category or --indices.")

    np.random.seed(args.seed)
    random.seed(args.seed)

    indices = CATEGORIES[args.category] if args.category else parse_int_list(args.indices)
    test_subjects = [str(s) for s in parse_int_list(args.test_subjects)]
    print(f"Capture indices: {len(indices)} | Test subjects: {len(test_subjects)}")

    # All unordered capture-index pairs within the category.
    all_id1, all_id2 = [], []
    for cnt, im_id in enumerate(indices):
        for im_next_id in indices[cnt + 1:]:
            all_id1.append(im_id)
            all_id2.append(im_next_id)
    print(f"Candidate index pairs: {len(all_id1)}")

    num_pairs = min(len(all_id1), args.num_index_pairs)
    pos_sel = np.random.choice(len(all_id1), size=num_pairs, replace=False)
    neg_sel = np.random.choice(len(all_id1), size=num_pairs, replace=False)
    pos_id1, pos_id2 = np.array(all_id1)[pos_sel], np.array(all_id2)[pos_sel]
    neg_id1, neg_id2 = np.array(all_id1)[neg_sel], np.array(all_id2)[neg_sel]

    # Positive pairs: same subject, different captures.
    pos_pairs = []
    for subject in test_subjects:
        for i1, i2 in zip(pos_id1, pos_id2):
            pos_pairs.append(f"{subject}/{args.prefix}_{i1}.png {subject}/{args.prefix}_{i2}.png")

    # Negative pairs: different subjects.
    neg_pairs = []
    for scnt, subject in enumerate(test_subjects):
        for next_subject in test_subjects[scnt + 1:]:
            for i1, i2 in zip(neg_id1, neg_id2):
                neg_pairs.append(f"{subject}/{args.prefix}_{i1}.png "
                                 f"{next_subject}/{args.prefix}_{i2}.png")

    total = min(len(pos_pairs), len(neg_pairs))
    all_pairs = pos_pairs[:total] + neg_pairs[:total]
    random.shuffle(all_pairs)
    print(f"Positive: {len(pos_pairs)} | Negative: {len(neg_pairs)} | Balanced total: {2 * total}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        f.write(f"#{total}\n")
        for pair in all_pairs:
            f.write(pair + "\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
