#!/usr/bin/env python3
"""Batch evaluation of face verification AUC per attribute subset.

Loads the recognition model once, then iterates over all attribute pair files
and computes ROC-AUC for each. Results are saved as pickle files compatible
with the existing compile_attribute_table.py reporting pipeline.

Usage:
    cd lfd_lensless_face_recog
    conda activate sony_project
    python experiments/attribute_evaluation/run_attribute_eval.py
"""

import os
import sys
import argparse
import pickle
from pathlib import Path

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import sklearn.metrics
from torch.utils.data import DataLoader
from tqdm import tqdm

# --- project imports --------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_DIR = REPO_ROOT / "shared"
if str(SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_DIR))
from models.recog_models import SENetCropped  # noqa: E402
import utils as ut  # noqa: E402


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class FlatFaceDataset:
    def get_pairs(self, pairs_file):
        im1, im2, labels = [], [], []
        with open(pairs_file, "r") as f:
            for line in f:
                ann = line.rstrip().split(" ")
                if ann[0][0] != "#":
                    label = int(ann[0].split("/")[0] == ann[1].split("/")[0])
                    im1.append(ann[0])
                    im2.append(ann[1])
                    labels.append(label)
        return im1, im2, labels

    def __init__(self, pairs_file, file_root):
        self.im1, self.im2, self.labels = self.get_pairs(pairs_file)
        self.file_root = file_root
        print(f"  Pairs: {len(self.labels)}, Pos ratio: {np.array(self.labels).sum() / len(self.labels):.3f}")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        im1_path = os.path.join(self.file_root, self.im1[idx].replace("meas_", "recon_"))
        im2_path = os.path.join(self.file_root, self.im2[idx].replace("meas_", "recon_"))
        label_tensor = torch.tensor([self.labels[idx]])

        im1 = cv2.imread(im1_path, -1)
        im1 = cv2.cvtColor(im1, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        im1 = torch.from_numpy(im1).permute(2, 0, 1).float()

        im2 = cv2.imread(im2_path, -1)
        im2 = cv2.cvtColor(im2, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        im2 = torch.from_numpy(im2).permute(2, 0, 1).float()

        return im1, im2, label_tensor, im1_path, im2_path


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------
class Extractor(nn.Module):
    def __init__(self, recog_model):
        super().__init__()
        self.recog_model = recog_model.recog_model
        self.mean_bgr = recog_model.mean_bgr

    def forward(self, x):
        x_norm = (x * 255.0) - self.mean_bgr.to(x.device)
        featr = self.recog_model(x_norm)[:, :, 0, 0]
        torch.cuda.current_stream().synchronize()
        return x, featr


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_pairs(val_loader, extractor, device):
    all_dist, all_lab = [], []
    with torch.no_grad():
        for val_data in tqdm(val_loader, desc="  Evaluating"):
            im1, im2, labels, _, _ = val_data
            ims = torch.cat((im1, im2), 0).to(device)
            _, feature = extractor(ims)
            f1 = F.normalize(feature[: im1.shape[0]], p=2, dim=1)
            f2 = F.normalize(feature[im1.shape[0] :], p=2, dim=1)
            dist = (f1 - f2).norm(p=2, dim=1)
            all_dist.extend(dist.cpu().numpy().tolist())
            all_lab.extend(labels.reshape(-1).numpy().tolist())

    fpr, tpr, thresholds = sklearn.metrics.roc_curve(
        np.array(all_lab), -np.array(all_dist)
    )
    roc_auc = sklearn.metrics.auc(fpr, tpr)
    return fpr, tpr, thresholds, roc_auc


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--gpu", type=int, default=5,
        help="CUDA visible device index (default 5)",
    )
    p.add_argument(
        "--pairs-dir",
        default=str(REPO_ROOT / "data" / "file_lists" / "evaluations" / "flatface5_rebuttal"),
        help="Directory containing attribute pair txt files",
    )
    p.add_argument(
        "--file-root",
        default=os.path.join(
            os.getenv("LENSLESS_DATASET_EVAL_ROOT",
                      str(REPO_ROOT / "artifacts" / "datasets")),
            "flatface_detected_104"),
        help="Root directory of reconstructed face images",
    )
    p.add_argument(
        "--ckpt",
        default=os.path.join(
            os.getenv("LENSLESS_RECOG_MODEL_ROOT",
                      str(REPO_ROOT / "artifacts" / "models" / "recog")),
            "flatface_senet_60idsfull_finetuned_from_lensed_v100", "best.tar"),
        help="Path to recognition model checkpoint",
    )
    p.add_argument(
        "--results-dir",
        default=str(REPO_ROOT / "experiments" / "attribute_evaluation" / "results"),
        help="Where to save per-attribute result pickle files",
    )
    p.add_argument(
        "--batch-size", type=int, default=4,
    )
    p.add_argument(
        "--num-workers", type=int, default=4,
    )
    p.add_argument(
        "--attributes", nargs="*", default=None,
        help="Specific attribute names to evaluate (default: all found in pairs-dir)",
    )
    p.add_argument(
        "--skip-existing", action="store_true",
        help="Skip attributes that already have a modelLFD.pkl result",
    )
    return p.parse_args()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} (CUDA_VISIBLE_DEVICES={args.gpu})")

    # --- discover attributes ------------------------------------------------
    pairs_dir = args.pairs_dir
    if args.attributes:
        attr_names = args.attributes
    else:
        attr_names = sorted(
            f.replace(".txt", "")
            for f in os.listdir(pairs_dir)
            if f.endswith(".txt")
        )
    print(f"Attributes to evaluate: {attr_names}")

    # --- load model ----------------------------------------------------------
    print(f"Loading checkpoint: {args.ckpt}")
    ckpt = torch.load(args.ckpt, map_location=device)
    opt = ckpt["opt"]
    opt.pretrained_recon = ""
    opt.norm_ratio = 0.0
    opt.shot_noise = 0.0
    opt.randomize_noise = False
    if not hasattr(opt, "num_classes"):
        opt.num_classes = 8631

    recog_model = SENetCropped(opt, senet_path=None, include_top=False).float()
    if isinstance(recog_model, torch.nn.DataParallel):
        ut.my_load_state_dict(recog_model.module, ckpt["pe_state_dict"])
    else:
        ut.my_load_state_dict(recog_model, ckpt["pe_state_dict"])

    extractor = Extractor(recog_model).to(device)
    extractor.eval()
    print("Model loaded.\n")

    # --- evaluate each attribute --------------------------------------------
    results_summary = {}
    for attr in attr_names:
        pair_file = os.path.join(pairs_dir, f"{attr}.txt")
        if not os.path.isfile(pair_file):
            print(f"[SKIP] {attr}: pair file not found ({pair_file})")
            continue

        result_dir = os.path.join(args.results_dir, attr)
        result_path = os.path.join(result_dir, "modelLFD.pkl")

        if args.skip_existing and os.path.isfile(result_path):
            with open(result_path, "rb") as f:
                existing = pickle.load(f)
            auc_val = existing.get("roc_auc", None)
            print(f"[SKIP] {attr}: already exists (AUC={auc_val})")
            results_summary[attr] = auc_val
            continue

        print(f"[EVAL] {attr}")
        dataset = FlatFaceDataset(pair_file, args.file_root)
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )

        fpr, tpr, thresholds, roc_auc = evaluate_pairs(loader, extractor, device)
        print(f"  AUC = {roc_auc:.6f}\n")

        metrics = {"fpr": fpr, "tpr": tpr, "thresholds": thresholds, "roc_auc": roc_auc}
        os.makedirs(result_dir, exist_ok=True)
        with open(result_path, "wb") as f:
            pickle.dump(metrics, f)
        print(f"  Saved: {result_path}")

        results_summary[attr] = roc_auc

    # --- summary -------------------------------------------------------------
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for attr, auc in sorted(results_summary.items(), key=lambda x: -(x[1] or 0)):
        print(f"  {attr:20s}  AUC = {auc:.6f}" if auc else f"  {attr:20s}  AUC = N/A")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
