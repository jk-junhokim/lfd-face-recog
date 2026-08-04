#!/usr/bin/env python3
"""5-fold face verification evaluation (final paper protocol).

Replaces prototype1final_5fold_complete.ipynb / prototype2final notebooks.
Evaluates the three published model variants (standard / simulated / LFD) over
the released 5-fold pair splits, reports per-fold and mean±std AUC, saves
per-fold metrics pickles, and renders the mean-ROC figure with a std band.

The simulated checkpoint and the standard-baseline SENet-50 weights differ per
prototype (selected with --eval-set), exactly matching the original notebooks:

    prototype1  simulated=prototype1_senet_vggf2_from_lensed_v303/latestEpoch_59.tar
                standard SENet weights = senet50_ft_weight.pkl
    prototype2  simulated=prototype2_senet_vggf2_from_lensed_v303/latestEpoch_56.tar
                standard SENet weights = senet50_scratch_weight.pkl

Usage:
    python experiments/scripts/final_tables/eval_5fold.py \
        --eval-set prototype1 --eval-type complete \
        --file-root $LENSLESS_DATASET_EVAL_ROOT/proto1_detected \
        --variants standard simulated lfd

Per-variant checkpoints default to the published registry under
--recog-model-root (LENSLESS_RECOG_MODEL_ROOT); override any of them with
--checkpoint-standard / --checkpoint-simulated / --checkpoint-lfd.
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

# Per-prototype settings: the simulated checkpoint and the standard-baseline
# SENet-50 weights both differ between prototypes (see module docstring).
EVAL_SETS = {
    "prototype1": {
        "folds_subdir": "prototype1_5folds",
        "simulated_ckpt": "prototype1_senet_vggf2_from_lensed_v303/latestEpoch_59.tar",
        "standard_senet": "senet50_ft_weight.pkl",
    },
    "prototype2": {
        "folds_subdir": "prototype2_5folds",
        "simulated_ckpt": "prototype2_senet_vggf2_from_lensed_v303/latestEpoch_56.tar",
        "standard_senet": "senet50_scratch_weight.pkl",
    },
}

REGISTRY = {
    "standard": {
        "label": "Standard",
        "ckpt": "lensed_senet_vggf2_from_scratch_v100/best.tar",
        "load_senet_weights": True,
    },
    "simulated": {
        "label": "Simulated",
        "ckpt": None,  # resolved per --eval-set from EVAL_SETS
        "load_senet_weights": False,
    },
    "lfd": {
        "label": "LFD (Ours)",
        "ckpt": "flatface_senet_60idsfull_finetuned_from_lensed_v100/best.tar",
        "load_senet_weights": False,
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-set", choices=sorted(EVAL_SETS), default="prototype1",
                        help="Which prototype's 5-fold splits / simulated ckpt / standard weights to use.")
    parser.add_argument("--eval-type", default="complete",
                        help="5-fold split family under data/file_lists/evaluations/<eval-set>_5folds/.")
    parser.add_argument("--folds-dir", default=None,
                        help="Explicit folds directory; default resolves from --eval-set/--eval-type.")
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument("--file-root", required=True,
                        help="Root of the detected/cropped face images, NOT proto1/recon (e.g. .../proto1_detected/). Generate with data/split_generation/generate_annotations.py.")
    parser.add_argument("--variants", nargs="+", choices=sorted(REGISTRY),
                        default=["standard", "simulated", "lfd"])
    for v in sorted(REGISTRY):
        parser.add_argument(f"--checkpoint-{v}", default=None,
                            help=f"Override checkpoint for the '{v}' variant.")
    parser.add_argument("--recog-model-root", default=PATHS.recog_model_root)
    parser.add_argument("--senet-weights", default=None,
                        help="Override SENet-50 VGGFace2 weight pkl for the standard variant "
                             "(default per --eval-set: prototype1=senet50_ft_weight.pkl, "
                             "prototype2=senet50_scratch_weight.pkl).")
    parser.add_argument("--results-root", default=os.path.join(PATHS.roc_root, "5fold"))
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
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tqdm import tqdm
    from models.recog_models import SENetCropped  # noqa: E402
    import utils as ut  # noqa: E402

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    eval_set_cfg = EVAL_SETS[args.eval_set]

    folds_dir = args.folds_dir or str(
        REPO_ROOT / "data" / "file_lists" / "evaluations" / eval_set_cfg["folds_subdir"] / args.eval_type)
    fold_files = [os.path.join(folds_dir, f"fold_{k + 1}.txt") for k in range(args.num_folds)]
    for fp in fold_files:
        if not os.path.exists(fp):
            sys.exit(f"Missing fold file: {fp}")
    print(f"Eval set : {args.eval_set}")
    print(f"Found {args.num_folds} fold files in {folds_dir}")

    results_root = os.path.join(args.results_root, args.eval_set, args.eval_type)
    os.makedirs(results_root, exist_ok=True)

    # Standard-baseline SENet weights differ per prototype (see EVAL_SETS).
    senet_weights = args.senet_weights or os.path.join(
        PATHS.model_root, "init_models", "senet50", eval_set_cfg["standard_senet"])

    def load_extractor(ckpt_path, load_senet):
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
        if load_senet:
            ut.senet_load_state_dict(recog_model.recog_model, senet_weights)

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
        return extractor

    class FlatFaceDataset:
        def __init__(self, pairs_file, file_root):
            self.im1, self.im2, self.labels = [], [], []
            with open(pairs_file) as f:
                for line in f:
                    ann = line.rstrip().split(" ")
                    if ann[0][0] != "#":
                        self.labels.append(int(ann[0].split("/")[0] == ann[1].split("/")[0]))
                        self.im1.append(ann[0])
                        self.im2.append(ann[1])
            self.file_root = file_root
            print(f"  Pairs: {len(self.labels)} | Pos ratio: "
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

    def evaluate_pairs(loader, extractor):
        all_dist, all_lab = [], []
        with torch.no_grad():
            for im1, im2, labels in tqdm(loader, desc="  Evaluating"):
                ims = torch.cat((im1, im2), 0).to(device)
                feature = extractor(ims)
                f1 = F.normalize(feature[: im1.shape[0]], p=2, dim=1)
                f2 = F.normalize(feature[im1.shape[0]:], p=2, dim=1)
                all_dist.extend((f1 - f2).norm(p=2, dim=1).cpu().numpy().tolist())
                all_lab.extend(labels.reshape(-1).numpy().tolist())
        fpr, tpr, _ = sklearn.metrics.roc_curve(np.array(all_lab), -np.array(all_dist))
        return fpr, tpr, sklearn.metrics.auc(fpr, tpr)

    # --- run all variants over all folds ----------------------------------------
    all_results = {}
    for variant in args.variants:
        cfg = REGISTRY[variant]
        # The simulated checkpoint is prototype-specific; others come from REGISTRY.
        default_ckpt = eval_set_cfg["simulated_ckpt"] if variant == "simulated" else cfg["ckpt"]
        ckpt_path = getattr(args, f"checkpoint_{variant}".replace("-", "_")) or \
            os.path.join(args.recog_model_root, default_ckpt)
        print(f"\n===== Model: {cfg['label']} =====")
        print(f"Checkpoint: {ckpt_path}")

        extractor = load_extractor(ckpt_path, cfg["load_senet_weights"])
        model_dir = os.path.join(results_root, cfg["label"].replace(" ", "_"))
        os.makedirs(model_dir, exist_ok=True)

        aucs = []
        for k, fold_file in enumerate(fold_files):
            print(f"  Fold {k + 1}/{args.num_folds}: {fold_file}")
            data = FlatFaceDataset(fold_file, args.file_root)
            loader = torch.utils.data.DataLoader(
                data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
            fpr, tpr, roc_auc = evaluate_pairs(loader, extractor)
            aucs.append(roc_auc)
            print(f"  Fold {k + 1} AUC = {roc_auc:.4f}")
            with open(os.path.join(model_dir, f"fold_{k + 1}.pkl"), "wb") as pf:
                pickle.dump({"fpr": fpr, "tpr": tpr, "roc_auc": roc_auc}, pf)

        all_results[cfg["label"]] = aucs
        del extractor
        torch.cuda.empty_cache()

    # --- summary -------------------------------------------------------------------
    print(f"\n--- 5-fold AUC Summary (eval_type = {args.eval_type}) ---")
    header = "  ".join(f"Fold{k + 1:>2}" for k in range(args.num_folds))
    print(f"{'Model':<20}  {header}  {'Mean':>7}  {'Std':>7}")
    for label, aucs in all_results.items():
        fold_vals = "  ".join(f"{a:.4f}" for a in aucs)
        print(f"{label:<20}  {fold_vals}  {np.mean(aucs):.4f}  {np.std(aucs):.4f}")

    # --- mean ROC figure with std band ----------------------------------------------
    common_fpr = np.linspace(0, 1, 500)
    fig, ax = plt.subplots(figsize=(7, 6))
    for variant in args.variants:
        label = REGISTRY[variant]["label"]
        model_dir = os.path.join(results_root, label.replace(" ", "_"))
        tprs, aucs = [], []
        for k in range(args.num_folds):
            with open(os.path.join(model_dir, f"fold_{k + 1}.pkl"), "rb") as pf:
                m = pickle.load(pf)
            order = np.argsort(m["fpr"])
            tprs.append(np.interp(common_fpr, np.array(m["fpr"])[order], np.array(m["tpr"])[order]))
            aucs.append(m["roc_auc"])
        mean_tpr, std_tpr = np.mean(tprs, axis=0), np.std(tprs, axis=0)
        ax.plot(common_fpr, mean_tpr, lw=2,
                label=f"{label} (AUC = {np.mean(aucs):.4f} +/- {np.std(aucs):.4f})")
        ax.fill_between(common_fpr, np.clip(mean_tpr - std_tpr, 0, 1),
                        np.clip(mean_tpr + std_tpr, 0, 1), alpha=0.12)

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    ax.set_title(f"5-fold ROC - {args.eval_type}")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.legend(loc="lower right")
    ax.grid(True)
    plt.tight_layout()
    fig_path = os.path.join(results_root, f"roc_{args.eval_type}_5fold.png")
    plt.savefig(fig_path, dpi=150)
    print(f"\nSaved ROC figure to {fig_path}")


if __name__ == "__main__":
    main()
