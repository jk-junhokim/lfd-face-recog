#!/usr/bin/env python3
"""Final-table face verification evaluation (paper Tables 2/5/6).

Replaces the prototype1final / prototype2final / mlafinal notebooks. Evaluates a
recognition model on a verification pair file and saves ROC metrics
(fpr/tpr/auc) as a pickle compatible with the visualization scripts and
compile_attribute_table.py-style aggregation.

Model variants (select with --variant, override with --checkpoint):

    lfd            LFD model finetuned on real lensless reconstructions
    simulated      model trained in simulation only (per --eval-set)
    standard       lensed baseline (SENet-50 VGGFace2 weights)
    fcfd-flatnet   FCFD comparison model on FlatNet reconstructions (mla set)
    fcfd-closed    FCFD comparison model on closed-form reconstructions (mla set)

Evaluation sets (--eval-set) pick the released pair files and the matching
reconstructed-faces dataset root:

    prototype1  prototype1 (LFD) evaluation, pairs data/file_lists/evaluations/prototype1
    prototype2  prototype2 evaluation,       pairs data/file_lists/evaluations/prototype2
    mla         MLA evaluation,              pairs data/file_lists/evaluations/mla

Usage:
    python experiments/scripts/final_tables/eval_final_tables.py \
        --eval-set prototype1 --eval-type hard --variant lfd \
        --file-root $LENSLESS_DATASET_EVAL_ROOT/proto1_detected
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

# Recognition checkpoints used for the published tables, relative to
# --recog-model-root (LENSLESS_RECOG_MODEL_ROOT).
CHECKPOINT_REGISTRY = {
    ("prototype1", "lfd"): "flatface_senet_60idsfull_finetuned_from_lensed_v100/best.tar",
    ("prototype1", "simulated"): "prototype1_senet_vggf2_from_lensed_v303/latestEpoch_59.tar",
    ("prototype1", "standard"): "lensed_senet_vggf2_from_scratch_v100/best.tar",
    ("prototype2", "lfd"): "flatface_senet_60idsfull_finetuned_from_lensed_v100/best.tar",
    ("prototype2", "simulated"): "prototype2_senet_vggf2_from_lensed_v303/latestEpoch_56.tar",
    ("prototype2", "standard"): "lensed_senet_vggf2_from_scratch_v100/best.tar",
    ("mla", "simulated"): "mla_v100/latestEpoch_59.tar",
    ("mla", "fcfd-flatnet"): "jasper_v101_flatnetrecons/best.tar",
    ("mla", "fcfd-closed"): "jasper_v100/latestEpoch_49.tar",
    ("mla", "standard"): "lensed_senet_vggf2_from_scratch_v100/best.tar",
}

VARIANT_LABELS = {
    "lfd": "LFD",
    "simulated": "SIMULATED",
    "standard": "STANDARD",
    "fcfd-flatnet": "FCFD-FlatNet",
    "fcfd-closed": "FCFD-Closed",
}

# Standard-baseline SENet-50 weights differ per eval set, matching the original
# notebooks: prototype2 used the from-scratch VGGFace2 weights, prototype1/mla
# used the fine-tuned weights.
STANDARD_SENET_WEIGHTS = {
    "prototype1": "senet50_ft_weight.pkl",
    "prototype2": "senet50_scratch_weight.pkl",
    "mla": "senet50_ft_weight.pkl",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-set", choices=["prototype1", "prototype2", "mla"], required=True)
    parser.add_argument("--eval-type", required=True,
                        help="Pair file name under the eval-set folder, e.g. complete/easy/hard/indoor/outdoor.")
    parser.add_argument("--variant", choices=sorted(VARIANT_LABELS), required=True,
                        help="Which trained recognition model to evaluate.")
    parser.add_argument("--checkpoint", default=None,
                        help="Explicit checkpoint path; overrides the registry entry.")
    parser.add_argument("--recog-model-root", default=PATHS.recog_model_root,
                        help="Root for registry checkpoints (LENSLESS_RECOG_MODEL_ROOT).")
    parser.add_argument("--file-root", required=True,
                        help="Root of the detected/cropped face images for this eval set "
                             "(e.g. .../proto1_detected/), NOT proto1/recon.")
    parser.add_argument("--pairs-file", default=None,
                        help="Explicit pair file; default resolves from --eval-set/--eval-type.")
    parser.add_argument("--senet-weights", default=None,
                        help="Override SENet-50 VGGFace2 weight pkl for the standard variant "
                             "(default per --eval-set: prototype1/mla=senet50_ft_weight.pkl, "
                             "prototype2=senet50_scratch_weight.pkl).")
    parser.add_argument("--results-root", default=os.path.join(PATHS.roc_root, "final_tables"),
                        help="Where to save the metrics pickle.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES value.")
    parser.add_argument("--save-roc-plot", action="store_true",
                        help="Also save a single-curve ROC png next to the pickle.")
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

    # --- resolve inputs ------------------------------------------------------
    if args.checkpoint:
        ckpt_path = args.checkpoint
    else:
        key = (args.eval_set, args.variant)
        if key not in CHECKPOINT_REGISTRY:
            sys.exit(f"No registry checkpoint for {key}; pass --checkpoint explicitly.")
        ckpt_path = os.path.join(args.recog_model_root, CHECKPOINT_REGISTRY[key])

    pairs_file = args.pairs_file or str(
        REPO_ROOT / "data" / "file_lists" / "evaluations" / args.eval_set / f"{args.eval_type}.txt")
    if not os.path.exists(pairs_file):
        sys.exit(f"Pair file not found: {pairs_file}")

    print(f"Eval set : {args.eval_set} / {args.eval_type}")
    print(f"Variant  : {args.variant}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Pairs    : {pairs_file}")
    print(f"Images   : {args.file_root}")

    # --- model ---------------------------------------------------------------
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

    if args.variant == "standard":
        # The standard baseline's SENet-50 weights are eval-set-specific.
        default_senet = STANDARD_SENET_WEIGHTS.get(args.eval_set, "senet50_ft_weight.pkl")
        senet_weights = args.senet_weights or os.path.join(
            PATHS.model_root, "init_models", "senet50", default_senet)
        print(f"Standard baseline: loading SENet weights {senet_weights}")
        ut.senet_load_state_dict(recog_model.recog_model, senet_weights)

    class Extractor(nn.Module):
        def __init__(self, recog_model):
            super().__init__()
            self.recog_model = recog_model.recog_model
            self.mean_bgr = recog_model.mean_bgr
            self.recog_face_size = recog_model.opt.recog_face_size

        def forward(self, x):
            x_norm = (x * 255.0) - self.mean_bgr.to(x.device)
            featr = self.recog_model(x_norm)[:, :, 0, 0]
            torch.cuda.current_stream().synchronize()
            return x, featr

    extractor = Extractor(recog_model).to(device)
    extractor.eval()

    # --- dataset --------------------------------------------------------------
    class FlatFaceDataset:
        def get_pairs(self, pairs_file):
            im1, im2, labels = [], [], []
            with open(pairs_file, "r") as f:
                for line in f:
                    ann = line.rstrip().split(" ")
                    if ann[0][0] != "#":
                        labels.append(int(ann[0].split("/")[0] == ann[1].split("/")[0]))
                        im1.append(ann[0])
                        im2.append(ann[1])
            return im1, im2, labels

        def __init__(self, pairs_file, file_root):
            self.im1, self.im2, self.labels = self.get_pairs(pairs_file)
            self.file_root = file_root
            print(f"Pairs: {len(self.labels)} | Pos ratio: "
                  f"{np.array(self.labels).sum() / len(self.labels):.3f}")

        def __len__(self):
            return len(self.labels)

        def _load(self, rel):
            path = os.path.join(self.file_root, rel.replace("meas_", "recon_"))
            im = cv2.imread(path, -1)
            if im is None:
                raise FileNotFoundError(path)
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            return torch.from_numpy(im).permute(2, 0, 1).float()

        def __getitem__(self, idx):
            return (self._load(self.im1[idx]), self._load(self.im2[idx]),
                    torch.tensor([self.labels[idx]]))

    data = FlatFaceDataset(pairs_file, args.file_root)
    loader = torch.utils.data.DataLoader(
        data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # --- evaluate --------------------------------------------------------------
    all_dist, all_lab = [], []
    with torch.no_grad():
        for im1, im2, labels in tqdm(loader, desc="Evaluating"):
            ims = torch.cat((im1, im2), 0).to(device)
            _, feature = extractor(ims)
            f1 = F.normalize(feature[: im1.shape[0]], p=2, dim=1)
            f2 = F.normalize(feature[im1.shape[0]:], p=2, dim=1)
            all_dist.extend((f1 - f2).norm(p=2, dim=1).cpu().numpy().tolist())
            all_lab.extend(labels.reshape(-1).numpy().tolist())

    fpr, tpr, thresholds = sklearn.metrics.roc_curve(np.array(all_lab), -np.array(all_dist))
    roc_auc = sklearn.metrics.auc(fpr, tpr)
    print(f"\nAUC = {roc_auc:.4f}")

    # --- save -------------------------------------------------------------------
    results_dir = os.path.join(args.results_root, args.eval_set, args.eval_type)
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, f"model{VARIANT_LABELS[args.variant]}.pkl")
    with open(results_path, "wb") as f:
        pickle.dump({"fpr": fpr, "tpr": tpr, "roc_auc": roc_auc}, f)
    print(f"Saved metrics to {results_path}")
    ut.tpr_fpr(results_path)

    if args.save_roc_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(fpr, tpr, lw=2, label=f"{VARIANT_LABELS[args.variant]} (AUC = {roc_auc:.4f})")
        plt.xlabel("FPR")
        plt.ylabel("TPR")
        plt.title(f"{args.eval_set} / {args.eval_type}")
        plt.grid(True)
        plt.legend(loc="lower right")
        plt.tight_layout()
        plot_path = results_path.replace(".pkl", "_roc.png")
        plt.savefig(plot_path, dpi=150)
        print(f"Saved ROC plot to {plot_path}")


if __name__ == "__main__":
    main()
