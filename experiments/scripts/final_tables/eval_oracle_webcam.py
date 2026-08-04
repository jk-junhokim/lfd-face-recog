#!/usr/bin/env python3
"""Oracle upper bound: standard detector + standard recognizer on WEBCAM (lensed) pairs.

For each verification pair, instead of the lensless reconstruction this evaluates
the clean *webcam* (lensed) capture of the same face through the standard
face-detection + recognition pipeline (FlatRCNN + FlatSENet). It is the
best-case "if you had a normal camera" upper bound for the lensless table, run
over the *same* 5-fold pair splits as eval_5fold.py so it is directly comparable
to the standard / simulated / LFD rows.

Replaces t3_evaluations/proto2WebcamEval(_aucOnly).ipynb.

The pair files reference `<subj>/meas_<i>.png`; the loader maps `meas` -> `webcam`
and reads the image from --file-root (the webcam/lensed image root). Pairs whose
webcam image is missing are skipped (matching the original notebook).

Usage:
    python experiments/scripts/final_tables/eval_oracle_webcam.py \
        --eval-set prototype1 --eval-type complete \
        --file-root $LENSLESS_DATASET_ROOT/proto1/webcam
"""

import os
import sys
import argparse
import pickle
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

REPO_ROOT = Path(__file__).resolve().parents[3]
SHARED_DIR = REPO_ROOT / "shared"
if str(SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_DIR))
sys.path.insert(0, str(REPO_ROOT))
from release_tools.paths import make_path_defaults  # noqa: E402

PATHS = make_path_defaults(REPO_ROOT)

# Standard ("clean") detector + recognizer — identical for both prototypes; only
# the pair splits differ by --eval-set.
DEFAULT_DETECT_CKPT = "clean_faces_fasterrcnn_new2_aflw+wider/best.tar"
DEFAULT_RECOG_CKPT = "clean_faces_FlatSENet/best.tar"

EVAL_SETS = {"prototype1": "prototype1_5folds", "prototype2": "prototype2_5folds"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-set", choices=sorted(EVAL_SETS), default="prototype1")
    parser.add_argument("--eval-type", default="complete",
                        help="5-fold split family under data/file_lists/evaluations/<eval-set>_5folds/.")
    parser.add_argument("--folds-dir", default=None)
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument("--file-root", required=True,
                        help="Root of the webcam (lensed) images, e.g. .../proto1/webcam/. proto1 only — proto2 and binary_cam have no lensed reference captures.")
    parser.add_argument("--detect-checkpoint", default=None,
                        help=f"Override; default <detect-model-root>/{DEFAULT_DETECT_CKPT}.")
    parser.add_argument("--recog-checkpoint", default=None,
                        help=f"Override; default <recog-model-root>/{DEFAULT_RECOG_CKPT}.")
    parser.add_argument("--detect-model-root", default=PATHS.detect_model_root)
    parser.add_argument("--recog-model-root", default=PATHS.recog_model_root)
    parser.add_argument("--results-root", default=os.path.join(PATHS.roc_root, "oracle_webcam"))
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
    from models.detect_models import FlatRCNN  # noqa: E402
    from models.recog_models import FlatSENet  # noqa: E402
    import utils as ut  # noqa: E402

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    detect_ckpt = args.detect_checkpoint or os.path.join(args.detect_model_root, DEFAULT_DETECT_CKPT)
    recog_ckpt = args.recog_checkpoint or os.path.join(args.recog_model_root, DEFAULT_RECOG_CKPT)

    folds_dir = args.folds_dir or str(
        REPO_ROOT / "data" / "file_lists" / "evaluations" / EVAL_SETS[args.eval_set] / args.eval_type)
    fold_files = [os.path.join(folds_dir, f"fold_{k + 1}.txt") for k in range(args.num_folds)]
    for fp in fold_files:
        if not os.path.exists(fp):
            sys.exit(f"Missing fold file: {fp}")
    print(f"Eval set : {args.eval_set} / {args.eval_type}")
    print(f"Detector : {detect_ckpt}")
    print(f"Recogniser: {recog_ckpt}")
    print(f"Webcam   : {args.file_root}")

    results_root = os.path.join(args.results_root, args.eval_set, args.eval_type)
    os.makedirs(results_root, exist_ok=True)

    # --- build standard detect + recog pipeline ----------------------------------
    ckpt_detect = torch.load(detect_ckpt, map_location=device)
    ckpt_recog = torch.load(recog_ckpt, map_location=device)

    opt_detect = ckpt_detect["opt"]
    opt_detect.pretrained_recon = ""
    opt_detect.norm_ratio = 0.0
    opt_detect.shot_noise = 0.0
    opt_detect.randomize_noise = False
    opt_detect.estimateH = 512
    opt_detect.estimateW = 512
    opt_detect.tm_gamma_op = 1.6

    opt_recog = ckpt_recog["opt"]
    opt_recog.pretrained_recon = ""
    opt_recog.norm_ratio = 0.0
    opt_recog.shot_noise = 0.0
    opt_recog.randomize_noise = False
    if not hasattr(opt_recog, "num_classes"):
        opt_recog.num_classes = 8631

    h = opt_detect.estimateH
    w = opt_detect.estimateW
    if opt_detect.binning:
        h = int((1 / opt_detect.bin_factor) * h)
        w = int((1 / opt_detect.bin_factor) * w)
    detect_model = FlatRCNN(opt_detect, h, w, 3).float().to(device)

    hr = opt_recog.estimateH
    wr = opt_recog.estimateW
    if opt_recog.binning:
        hr = int((1 / opt_recog.bin_factor) * hr)
        wr = int((1 / opt_recog.bin_factor) * wr)
    recog_model = FlatSENet(opt_recog, hr, wr, 3, senet_path=None, include_top=False).float()

    ut.my_load_state_dict(detect_model, ckpt_detect["pe_state_dict"])
    ut.my_load_state_dict(recog_model, ckpt_recog["pe_state_dict"])

    class Extractor(nn.Module):
        def __init__(self, detect_model, recog_model):
            super().__init__()
            self.detect_model = detect_model
            self.recog_model = recog_model.recog_model
            self.mean_bgr = recog_model.mean_bgr
            self.recog_face_size = recog_model.opt.recog_face_size

        def resizeAndPad(self, image, x1, y1, w, h):
            C, H, W = image.shape
            size = max(w, h)
            end_x, end_y = x1 + size, y1 + size
            end_x_clip, end_y_clip = min(end_x, W), min(end_y, H)
            crop = image[:, y1:end_y_clip, x1:end_x_clip]
            pad_right, pad_bottom = end_x - end_x_clip, end_y - end_y_clip
            if pad_right > 0 or pad_bottom > 0:
                crop = F.pad(crop, pad=[0, pad_right, 0, pad_bottom], mode="replicate")
            return crop

        def forward(self, x):
            op, pred = self.detect_model(x, None, None, None)
            op_crop = []
            for ii in range(x.shape[0]):
                scores = pred[ii]["scores"]
                boxes = pred[ii]["boxes"][scores > 0.9, :]
                if boxes.shape[0] != 0:
                    bx, by = boxes[0][0], boxes[0][1]
                    bw, bh = boxes[0][2] - boxes[0][0], boxes[0][3] - boxes[0][1]
                    temp = self.resizeAndPad(op[ii], int(bx), int(by), int(bw), int(bh)).unsqueeze(0)
                else:
                    temp = op[ii, ::][None, ::]
                op_crop.append(F.interpolate(temp, size=(self.recog_face_size, self.recog_face_size), mode="bilinear"))
            op_crop = torch.cat(op_crop)
            op_crop = (op_crop * 255.0) - self.mean_bgr
            featr = self.recog_model(op_crop)[:, :, 0, 0]
            torch.cuda.current_stream().synchronize()
            return featr

    extractor = Extractor(detect_model, recog_model).to(device)
    extractor.eval()

    class WebcamPairDataset:
        def __init__(self, pairs_file, file_root, DR=8):
            self.file_root = file_root
            self.DR = DR
            self.im1, self.im2, self.labels = [], [], []
            self.skipped = 0
            with open(pairs_file) as f:
                for line in f:
                    line = line.strip()
                    ann = line.split(" ")
                    if not line or line.startswith("#") or len(ann) < 2:
                        continue
                    p1 = os.path.join(file_root, ann[0].replace("meas", "webcam"))
                    p2 = os.path.join(file_root, ann[1].replace("meas", "webcam"))
                    if not os.path.exists(p1) or not os.path.exists(p2):
                        self.skipped += 1
                        continue
                    self.labels.append(int(ann[0].split("/")[0] == ann[1].split("/")[0]))
                    self.im1.append(ann[0].replace("meas", "webcam"))
                    self.im2.append(ann[1].replace("meas", "webcam"))

        def __len__(self):
            return len(self.labels)

        def _load(self, rel):
            im = cv2.imread(os.path.join(self.file_root, rel), -1)
            if im is None:
                raise FileNotFoundError(os.path.join(self.file_root, rel))
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / ((2 ** self.DR) - 1)
            return torch.from_numpy(im).permute(2, 0, 1).float()

        def __getitem__(self, idx):
            return self._load(self.im1[idx]), self._load(self.im2[idx]), torch.tensor([self.labels[idx]])

    def evaluate_pairs(loader):
        all_dist, all_lab = [], []
        with torch.no_grad():
            for im1, im2, labels in tqdm(loader, desc="  Evaluating", leave=False):
                ims = torch.cat((im1, im2), 0).to(device)
                feature = extractor(ims)
                f1 = F.normalize(feature[: im1.shape[0]], p=2, dim=1)
                f2 = F.normalize(feature[im1.shape[0]:], p=2, dim=1)
                all_dist.extend((f1 - f2).norm(p=2, dim=1).cpu().numpy().tolist())
                all_lab.extend(labels.reshape(-1).numpy().tolist())
        fpr, tpr, _ = sklearn.metrics.roc_curve(np.array(all_lab), -np.array(all_dist))
        return fpr, tpr, sklearn.metrics.auc(fpr, tpr)

    aucs = []
    for k, fold_file in enumerate(fold_files):
        data = WebcamPairDataset(fold_file, args.file_root, 8)
        loader = torch.utils.data.DataLoader(
            data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        fpr, tpr, roc_auc = evaluate_pairs(loader)
        aucs.append(roc_auc)
        pos = float(np.mean(data.labels)) if len(data.labels) else 0.0
        print(f"  Fold {k + 1}: AUC = {roc_auc:.4f}  (pairs={len(data)}, pos={pos:.3f}, "
              f"skipped_missing_webcam={data.skipped})")
        with open(os.path.join(results_root, f"fold_{k + 1}.pkl"), "wb") as pf:
            pickle.dump({"fpr": fpr, "tpr": tpr, "roc_auc": roc_auc}, pf)

    print(f"\nOracle (standard model on webcam) — {args.eval_set} / {args.eval_type}")
    print(f"  per-fold: {'  '.join(f'{a:.4f}' for a in aucs)}")
    print(f"  mean={np.mean(aucs):.4f}  std={np.std(aucs):.4f}")


if __name__ == "__main__":
    main()
