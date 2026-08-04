#!/usr/bin/env python3
"""Random 80/20 train/val split of an annotation list.

Replaces the small split notebook used for the webcam/jasper training lists.

Usage:
    python data/split_generation/split_train_val.py \
        --input data/file_lists/jasperTrain_webcam/webcam60ids_annots.txt \
        --train-out data/file_lists/jasperTrain_webcam/webcam60ids_train.txt \
        --val-out data/file_lists/jasperTrain_webcam/webcam60ids_val.txt
"""

import random
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="Annotation txt to split.")
    parser.add_argument("--train-out", required=True)
    parser.add_argument("--val-out", required=True)
    parser.add_argument("--train-frac", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.input) as f:
        lines = f.readlines()

    random.seed(args.seed)
    random.shuffle(lines)
    split_idx = int(args.train_frac * len(lines))

    with open(args.train_out, "w") as f:
        f.writelines(lines[:split_idx])
    with open(args.val_out, "w") as f:
        f.writelines(lines[split_idx:])

    print(f"{len(lines)} rows -> {split_idx} train / {len(lines) - split_idx} val")


if __name__ == "__main__":
    main()
