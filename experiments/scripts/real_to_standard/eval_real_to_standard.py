#!/usr/bin/env python3
"""Cross-domain verification: lensless reconstruction vs standard (lensed) image.

Replaces the prototype1ToStandardEval / jasperToStandardEval notebooks. The first
image of every pair is loaded from the lensless reconstruction root, the
second from the lensed (webcam) root, measuring the recognition gap between
the two domains.

Eval sets:
    flatface  LFD prototype1 captures; pair entries <subj>/meas_<i>.png are
              remapped to recon_<i>.png (lensless) and webcam_<i>.png (lensed)
    jasper    FCFD comparison data; pair entries are zero-padded raw indices
              resolved in both roots

Model variants (--variant, override with --checkpoint):
    lfd            LFD model finetuned on real lensless reconstructions
    simulated      simulation-only model
    standard       model trained on clean lensed faces (clean_faces_FlatSENet)
    fcfd-flatnet   FCFD model on FlatNet reconstructions (jasper set)
    fcfd-closed    FCFD model on closed-form reconstructions (jasper set)

Usage:
    python experiments/scripts/real_to_standard/eval_real_to_standard.py \
        --eval-set flatface --eval-type easy --variant lfd \
        --lensless-root $LENSLESS_DATASET_EVAL_ROOT/flatface_detected_104 \
        --standard-root $LENSLESS_DATASET_EVAL_ROOT/webcam_detected_104
"""

import os
import sys
import argparse
import pickle
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

# --- project imports --------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[3]
SHARED_DIR = REPO_ROOT / "shared"
if str(SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_DIR))
sys.path.insert(0, str(REPO_ROOT))
from release_tools.paths import make_path_defaults  # noqa: E402

PATHS = make_path_defaults(REPO_ROOT)

CHECKPOINT_REGISTRY = {
    "lfd": "flatface_senet_60idsfull_finetuned_from_lensed_v100/best.tar",
    "simulated": "prototype1_senet_vggf2_from_lensed_v303/latestEpoch_59.tar",
    "standard": "clean_faces_FlatSENet/best.tar",
    "fcfd-flatnet": "jasper_v101_flatnetrecons/best.tar",
    "fcfd-closed": "jasper_v100/latestEpoch_49.tar",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-set", choices=["flatface", "jasper"], required=True)
    parser.add_argument("--eval-type", required=True,
                        help="Pair file name under the eval-set folder (e.g. easy, easy4).")
    parser.add_argument("--variant", choices=sorted(CHECKPOINT_REGISTRY), required=True)
    parser.add_argument("--checkpoint", default=None,
                        help="Explicit checkpoint path; overrides the registry entry.")
    parser.add_argument("--recog-model-root", default=PATHS.recog_model_root)
    parser.add_argument("--lensless-root", required=True,
                        help="Root of lensless reconstruction face crops.")
    parser.add_argument("--standard-root", required=True,
                        help="Root of lensed (webcam) face crops.")
    parser.add_argument("--pairs-file", default=None,
                        help="Explicit pair file; default resolves from --eval-set/--eval-type.")
    parser.add_argument("--results-root", default=os.path.join(PATHS.roc_root, "real_to_standard"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES value.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import cv2
    import sklearn.metrics
    from tqdm import tqdm
    from models.recog_models import SENetCropped  # noqa: E402
    import utils as ut  # noqa: E402

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ckpt_path = args.checkpoint or os.path.join(
        args.recog_model_root, CHECKPOINT_REGISTRY[args.variant])
    pairs_file = args.pairs_file or str(
        REPO_ROOT / "data" / "file_lists" / "evaluations" / args.eval_set / f"{args.eval_type}.txt")
    if not os.path.exists(pairs_file):
        sys.exit(f"Pair file not found: {pairs_file}")

    print(f"Eval set : {args.eval_set} / {args.eval_type}")
    print(f"Variant  : {args.variant}")
    print(f"Checkpoint: {ckpt_path}")

    # --- model -----------------------------------------------------------------
    ckpt_recog = torch.load(ckpt_path, map_location=device)
    opt_recog = ckpt_recog["opt"]
    opt_recog.pretrained_recon = ""
    opt_recog.norm_ratio = 0.0
    opt_recog.shot_noise = 0.0
    opt_recog.randomize_noise = False
    if not hasattr(opt_recog, "num_classes"):
        opt_recog.num_classes = 8631

    recog_model = SENetCropped(opt_recog, senet_path=None, include_top=False).float()
    ut.my_load_state_dict(recog_model, ckpt_recog["pe_state_dict"])

    class Extractor(nn.Module):
        def __init__(self, recog_model):
            super().__init__()
            self.recog_model = recog_model.recog_model
            self.mean_bgr = recog_model.mean_bgr

        def forward(self, x):
            x_norm = (x * 255.0) - self.mean_bgr.to(x.device)
            featr = self.recog_model(x_norm)[:, :, 0, 0]
            torch.cuda.current_stream().synchronize()
            return featr

    extractor = Extractor(recog_model).to(device)
    extractor.eval()

    # --- dataset ------------------------------------------------------------------
    def load_image(path):
        im = cv2.imread(path, -1)
        if im is None:
            raise FileNotFoundError(path)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return torch.from_numpy(im).permute(2, 0, 1).float()

    class CrossDomainDataset:
        """Pairs of (lensless reconstruction, lensed webcam image)."""

        def __init__(self, pairs_file, lensless_root, standard_root, jasper_naming):
            self.lensless_root = lensless_root
            self.standard_root = standard_root
            self.im1, self.im2, self.labels = [], [], []

            with open(pairs_file) as f:
                for line in f:
                    line = line.strip()
                    ann = line.split(" ")
                    if not line or line.startswith("#") or ".DS_Store" in line or len(ann) < 2:
                        continue

                    if jasper_naming:
                        # entries are <subj>/<idx>.png; images stored zero-padded
                        rel1 = self._zero_pad(ann[0])
                        rel2 = self._zero_pad(ann[1])
                        if not (os.path.exists(os.path.join(lensless_root, rel1)) and
                                os.path.exists(os.path.join(standard_root, rel2))):
                            print(f"Missing pair, skipping: {ann[0]} {ann[1]}")
                            continue
                    else:
                        rel1 = ann[0].replace("meas_", "recon_")
                        rel2 = ann[1].replace("meas_", "webcam_")

                    self.im1.append(rel1)
                    self.im2.append(rel2)
                    self.labels.append(int(ann[0].split("/")[0] == ann[1].split("/")[0]))

            print(f"Pairs: {len(self.labels)} | Pos ratio: "
                  f"{np.array(self.labels).sum() / len(self.labels):.3f}")

        @staticmethod
        def _zero_pad(entry):
            folder, fname = entry.split("/")
            return os.path.join(folder, f"{int(fname[:-4]):03d}.png")

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            return (load_image(os.path.join(self.lensless_root, self.im1[idx])),
                    load_image(os.path.join(self.standard_root, self.im2[idx])),
                    torch.tensor([self.labels[idx]]))

    data = CrossDomainDataset(pairs_file, args.lensless_root, args.standard_root,
                              jasper_naming=(args.eval_set == "jasper"))
    loader = torch.utils.data.DataLoader(
        data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # --- evaluate --------------------------------------------------------------------
    all_dist, all_lab = [], []
    with torch.no_grad():
        for im1, im2, labels in tqdm(loader, desc="Evaluating"):
            ims = torch.cat((im1, im2), 0).to(device)
            feature = extractor(ims)
            f1 = F.normalize(feature[: im1.shape[0]], p=2, dim=1)
            f2 = F.normalize(feature[im1.shape[0]:], p=2, dim=1)
            all_dist.extend((f1 - f2).norm(p=2, dim=1).cpu().numpy().tolist())
            all_lab.extend(labels.reshape(-1).numpy().tolist())

    fpr, tpr, _ = sklearn.metrics.roc_curve(np.array(all_lab), -np.array(all_dist))
    roc_auc = sklearn.metrics.auc(fpr, tpr)
    print(f"\nAUC = {roc_auc:.4f}")

    results_dir = os.path.join(args.results_root, args.eval_set, args.eval_type)
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, f"{args.variant}.pkl")
    with open(results_path, "wb") as f:
        pickle.dump({"fpr": fpr, "tpr": tpr, "roc_auc": roc_auc}, f)
    print(f"Saved metrics to {results_path}")
    ut.tpr_fpr(results_path)


if __name__ == "__main__":
    main()
