#!/usr/bin/env python3
"""Merge per-subject indoor/outdoor capture folders into a numbered dataset.

Replaces the reindex_* notebooks. Captures collected as
<indoor_root>/<subject_name>/ and <outdoor_root>/<subject_name>_outdoor/
are copied into <output_root>/<subject_id>/<prefix>_<index>.png with
contiguous 1-based indices (indoor captures first, then outdoor).

Subject identities are mapped through an external JSON file
({"subject_name": id, ...}) so that no participant names are stored in this
repository. See subject_map_template.json for the expected format.

Usage:
    python data/list_generation/reindex_captures.py \
        --indoor-root <captures>/data_captures_indoor \
        --outdoor-root <captures>/data_captures_outdoor \
        --output-root <dataset_root>/flatface_104 \
        --subject-map subject_map.json \
        --prefix meas

    # webcam (lensed reference) captures from the same sessions
    python data/list_generation/reindex_captures.py ... --prefix webcam

    # convert raw .tiff captures to .png while merging (prototype2 / MLA flow)
    python data/list_generation/reindex_captures.py ... --convert-tiff
"""

import os
import sys
import glob
import json
import shutil
import argparse

import cv2
from natsort import natsorted


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--indoor-root", required=True,
                        help="Folder holding <subject_name>/ capture folders.")
    parser.add_argument("--outdoor-root", required=True,
                        help="Folder holding <subject_name>_outdoor/ capture folders.")
    parser.add_argument("--output-root", required=True,
                        help="Destination dataset root (creates <id>/ subfolders).")
    parser.add_argument("--subject-map", required=True,
                        help="JSON file mapping subject_name -> integer id (kept private).")
    parser.add_argument("--prefix", default="meas",
                        help="Capture filename prefix to collect and write (meas, webcam, ...).")
    parser.add_argument("--outdoor-suffix", default="_outdoor",
                        help="Suffix appended to subject names in the outdoor root.")
    parser.add_argument("--expected-count", type=int, default=0,
                        help="If set, warn when a subject has a different number of captures.")
    parser.add_argument("--convert-tiff", action="store_true",
                        help="Source captures are .tiff; convert to .png while copying.")
    return parser.parse_args()


def collect_paths(args, name):
    if args.convert_tiff:
        pattern = "*.tiff"
    else:
        pattern = f"{args.prefix}_*.png"
    indoor = natsorted(glob.glob(os.path.join(args.indoor_root, name, pattern)))
    outdoor = natsorted(glob.glob(os.path.join(args.outdoor_root, name + args.outdoor_suffix, pattern)))
    return indoor + outdoor


def main():
    args = parse_args()

    with open(args.subject_map) as f:
        subjects = json.load(f)
    print(f"Subjects in map: {len(subjects)}")

    os.makedirs(args.output_root, exist_ok=True)
    total = 0

    for name, subject_id in sorted(subjects.items(), key=lambda kv: kv[1]):
        paths = collect_paths(args, name)
        if not paths:
            print(f"WARNING: no captures found for '{name}' (id {subject_id})")
            continue
        if args.expected_count and len(paths) != args.expected_count:
            print(f"WARNING: subject id {subject_id} has {len(paths)} captures "
                  f"(expected {args.expected_count})")

        subject_folder = os.path.join(args.output_root, str(subject_id))
        os.makedirs(subject_folder, exist_ok=True)

        for new_index, src in enumerate(paths, start=1):
            dst = os.path.join(subject_folder, f"{args.prefix}_{new_index}.png")
            if args.convert_tiff:
                img = cv2.imread(src, cv2.IMREAD_UNCHANGED)
                if img is None:
                    sys.exit(f"Failed to read: {src}")
                cv2.imwrite(dst, img)
            else:
                shutil.copy(src, dst)

        total += len(paths)
        print(f"Subject {subject_id}: {len(paths)} captures -> {subject_folder}")

    print(f"Done. {total} captures across {len(subjects)} subjects in {args.output_root}")


if __name__ == "__main__":
    main()
