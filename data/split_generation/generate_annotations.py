#!/usr/bin/env python3
"""Generate face bounding-box annotation lists with a trained FlatRCNN detector.

Replaces the save_bboxes / split_*_detect / extract_bboxes notebooks. Runs the
detection model over every capture of the selected subjects and writes one
annotation row per image:

    <relative_image_path>,<detected 0|1>,<x>,<y>,<h>,<w>

The resulting txt files are the training annotation lists consumed by
training/s2_main (and the file lists released under data/file_lists/).

Usage:
    # lensless (raw bayer) captures
    python data/split_generation/generate_annotations.py \
        --detect-checkpoint <detect_model_root>/FlatRCNN_..._rawproc_prototype1_v3/best.tar \
        --psf <psf_root>/psf_30cm_flatlens-v2_y16.tiff \
        --dataset-root <dataset_root>/flatface_104 \
        --subjects 1-30,75-104 \
        --output data/file_lists/train_lists/flatface60ids_annots.txt

    # webcam (lensed RGB) captures
    python data/split_generation/generate_annotations.py --webcam ...
"""

import os
import sys
import time
import argparse
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

# --- project imports --------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_DIR = REPO_ROOT / "shared"
if str(SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_DIR))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detect-checkpoint", required=True,
                        help="Trained FlatRCNN detection checkpoint (.tar).")
    parser.add_argument("--psf", default="",
                        help="PSF tiff for the prototype (required for lensless captures).")
    parser.add_argument("--dataset-root", required=True,
                        help="Dataset root holding <subject_id>/ capture folders.")
    parser.add_argument("--subjects", required=True,
                        help="Subject ids: comma list and/or ranges, e.g. '1-30,75-104'.")
    parser.add_argument("--output", required=True,
                        help="Annotation txt to write.")
    parser.add_argument("--webcam", action="store_true",
                        help="Captures are lensed webcam RGB images instead of raw bayer.")
    parser.add_argument("--keep-undetected", action="store_true", default=True,
                        help="Keep rows where no face was detected (bbox covers full image).")
    parser.add_argument("--drop-undetected", dest="keep_undetected", action="store_false",
                        help="Drop images where no face was detected.")
    parser.add_argument("--estimate-size", type=int, default=512,
                        help="Detector reconstruction size (estimateH/W).")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES value.")
    return parser.parse_args()


def parse_subjects(spec):
    out = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            lo, hi = token.split("-")
            out.extend(str(i) for i in range(int(lo), int(hi) + 1))
        else:
            out.append(token)
    return out


def main():
    args = parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    import torch
    from tqdm import tqdm
    from models.detect_models import FlatRCNN  # noqa: E402
    from flatface_utils import (  # noqa: E402
        BBoxGen, BBoxGenWebcam, FlatFaceBBoxDataset, WebcamBBoxDataset,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ckpt = torch.load(args.detect_checkpoint, map_location=device)
    opt = ckpt["opt"]
    opt.pretrained_recon = ""
    opt.norm_ratio = 0.0
    opt.shot_noise = 0.0
    opt.randomize_noise = False
    opt.estimateH = args.estimate_size
    opt.estimateW = args.estimate_size
    opt.tm_gamma_op = 1.6
    if args.psf:
        opt.psf_path = args.psf

    height, width = opt.estimateH, opt.estimateW
    if opt.binning:
        height = int((1 / opt.bin_factor) * height)
        width = int((1 / opt.bin_factor) * width)

    pe = FlatRCNN(opt, height, width, 3)
    pe = pe.float().to(device)
    pe.load_state_dict(ckpt["pe_state_dict"])
    print(f"Loaded FlatRCNN from {args.detect_checkpoint}")

    subjects = parse_subjects(args.subjects)
    print(f"Subjects ({len(subjects)}): {subjects}")

    if args.webcam:
        bboxgen = BBoxGenWebcam(pe, None).to(device)
        data = WebcamBBoxDataset(args.dataset_root, 8, subjects)
    else:
        bboxgen = BBoxGen(pe, None).to(device)
        data = FlatFaceBBoxDataset(args.dataset_root, 8, subjects)
    bboxgen.eval()

    loader = torch.utils.data.DataLoader(
        data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    print(f"Images: {len(data)}")

    annot_rows = []
    start = time.time()
    with torch.no_grad():
        for im, label, im_path in tqdm(loader, desc="Detecting"):
            im = im.to(device)
            bbox, det_labels = bboxgen(im)
            det_labels = det_labels.cpu().reshape(-1, 1)
            annot_batch = torch.cat((det_labels, bbox), dim=1).numpy()

            for ii in range(annot_batch.shape[0]):
                if not args.keep_undetected and annot_batch[ii, 0] == 0:
                    continue
                rel_path = im_path[ii].replace(args.dataset_root, "")
                annot_rows.append([rel_path] + annot_batch[ii, :5].tolist())

    print(f"Detection took {time.time() - start:.1f}s")
    print(f"Rows: {len(annot_rows)} | Success rate: {len(annot_rows) / len(data):.4f}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for row in annot_rows:
            f.write("{0},{1},{2},{3},{4},{5}\n".format(*row))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
