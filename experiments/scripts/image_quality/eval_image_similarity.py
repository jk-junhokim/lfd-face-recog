#!/usr/bin/env python3
"""Perceptual image-quality metrics between reconstructions and lensed images.

Replaces the similarity_lfd / similarity_fcfd notebooks (paper Table 3).
Computes Contextual Loss (CX), LPIPS, and DreamSim between each lensless
reconstruction and the matching lensed (webcam) capture, averaged over the
images referenced by a verification pair file.

Naming schemes:
    lfd    pair entries <subj>/meas_<i>.png; reconstruction root uses
           recon_<i>.png and the lensed root uses webcam_<i>.png
    fcfd   pair entries <subj>/<i>.png; both roots store zero-padded
           <subj>/00i.png with identical names

Extra dependencies: lpips, dreamsim, contextual_loss
(https://github.com/S-aiueo32/contextual_loss_pytorch).

Usage:
    python experiments/scripts/image_quality/eval_image_similarity.py \
        --naming lfd \
        --recon-root $LENSLESS_DATASET_EVAL_ROOT/flatface_detected_104 \
        --standard-root $LENSLESS_DATASET_EVAL_ROOT/webcam_detected_104 \
        --pairs-file data/file_lists/evaluations/flatface/easy.txt
"""

import os
import sys
import argparse
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

REPO_ROOT = Path(__file__).resolve().parents[3]
SHARED_DIR = REPO_ROOT / "shared"
if str(SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_DIR))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--naming", choices=["lfd", "fcfd"], required=True,
                        help="Filename scheme of the pair file / image roots.")
    parser.add_argument("--recon-root", required=True,
                        help="Root of lensless reconstruction face crops.")
    parser.add_argument("--standard-root", required=True,
                        help="Root of lensed (webcam) face crops.")
    parser.add_argument("--pairs-file", required=True,
                        help="Verification pair file listing the images to score.")
    parser.add_argument("--max-images", type=int, default=50000)
    parser.add_argument("--cx-band-width", type=float, default=0.1)
    parser.add_argument("--cx-vgg-layer", default="relu4_4",
                        help="VGG layer for the contextual loss (paper used relu4_4).")
    parser.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES value.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    import torch
    import torchvision.transforms as T
    from PIL import Image
    from tqdm import tqdm
    import lpips
    from dreamsim import dreamsim
    from contextual_loss import ContextualLoss

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    dreamsim_model, dreamsim_preprocess = dreamsim(pretrained=True, device=device)
    cx_loss = ContextualLoss(band_width=args.cx_band_width, use_vgg=True,
                             vgg_layer=args.cx_vgg_layer).to(device)

    transform = T.Compose([T.Resize((224, 224)), T.ToTensor()])

    def load_img(path):
        pil_img = Image.open(path).convert("RGB")
        return pil_img, transform(pil_img).unsqueeze(0).to(device)

    # --- collect first-image entries from the pair file --------------------------
    entries = []
    with open(args.pairs_file) as f:
        for idx, line in enumerate(f):
            if idx >= args.max_images:
                break
            line = line.strip()
            ann = line.split(" ")
            if not line or line.startswith("#") or ".DS_Store" in line or len(ann) < 2:
                continue
            entries.append(ann[0])
    print(f"Images to score: {len(entries)}")

    cx_scores, lpips_scores, dreamsim_scores = [], [], []
    errors = 0
    for entry in tqdm(entries, desc="Scoring"):
        if args.naming == "lfd":
            rel_recon = entry.replace("meas_", "recon_")
            rel_standard = entry.replace("meas_", "webcam_")
        else:
            folder, fname = entry.split("/")
            rel_recon = rel_standard = os.path.join(folder, f"{int(fname[:-4]):03d}.png")

        p1 = Path(args.recon_root) / rel_recon
        p2 = Path(args.standard_root) / rel_standard
        try:
            pil1, x1 = load_img(p1)
            pil2, x2 = load_img(p2)

            cx_scores.append(cx_loss(x1, x2).item())
            lpips_scores.append(lpips_fn(x1, x2).item())

            d1 = dreamsim_preprocess(pil1).to(device)
            d2 = dreamsim_preprocess(pil2).to(device)
            dreamsim_scores.append(dreamsim_model(d1, d2).item())
        except Exception as e:  # noqa: BLE001 - report and continue
            errors += 1
            print(f"Error on {entry}: {e}")

    if errors:
        print(f"WARNING: {errors} image pairs failed to load")

    print("\n=== Average Scores ===")
    for name, scores in (("CX", cx_scores), ("LPIPS", lpips_scores),
                         ("DreamSim", dreamsim_scores)):
        print(f"{name:<10}: {sum(scores) / len(scores):.4f}  (n={len(scores)})")


if __name__ == "__main__":
    main()
