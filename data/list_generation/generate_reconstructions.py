#!/usr/bin/env python3
"""Reconstruct face images from raw lensless captures with a trained FlatNet.

Replaces the gen_fnrecons_* notebooks. A trained reconstruction checkpoint is
loaded and every raw measurement under --input-root/<subject>/ is debayered,
center-cropped, reconstructed, tone-mapped, and written to
--output-root/<subject>/recon_<index>.png.

Presets reproduce the exact configurations used for the released models:

    prototype1  FlatNet trained on prototype1 captures; color calibration + tone curve
    prototype2  FlatNet trained on prototype2 captures; gamma-only output mapping
    mla         FlatNet trained on MLA captures; horizontal center shift +150 px

Usage:
    python data/list_generation/generate_reconstructions.py \
        --preset prototype1 \
        --checkpoint <recon_model_root>/FlatNet_..._rawproc_prototype1/best.tar \
        --psf <psf_root>/psf_30cm_flatlens-v2_y16.tiff \
        --input-root <dataset_root>/flatface_104 \
        --output-root <dataset_root>/flatface_fnrecons_colorcalib

Every preset value can be overridden from the command line.
"""

import os
import sys
import argparse
import glob
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

# --- project imports --------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[2]
SHARED_DIR = REPO_ROOT / "shared"
if str(SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_DIR))


PRESETS = {
    "prototype1": {
        "psf_name": "psf_30cm_flatlens-v2_y16.tiff",
        "color_calib": True,        # measurement color calibration
        "psf_color_calib": True,    # FlatNetColorCalib (calibrated PSF)
        "output_transform": "tone_gamma",
        "gamma": 1.6,
        "center_shift": (0, 0),
    },
    "prototype2": {
        "psf_name": "psf_30cm_flatlens-v1_y16.tiff",
        "color_calib": False,
        "psf_color_calib": False,
        "output_transform": "gamma",
        "gamma": 1.3,
        "center_shift": (0, 0),
    },
    "mla": {
        "psf_name": "psf_mla.tiff",
        "color_calib": False,
        "psf_color_calib": False,
        "output_transform": "gamma",
        "gamma": 1.3,
        "center_shift": (0, 150),
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", choices=sorted(PRESETS), required=True,
                        help="Prototype configuration to reproduce.")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to the trained reconstruction checkpoint (.tar).")
    parser.add_argument("--psf", required=True,
                        help="Path to the PSF tiff for this prototype.")
    parser.add_argument("--input-root", required=True,
                        help="Dataset root holding <subject>/ folders of raw captures.")
    parser.add_argument("--output-root", required=True,
                        help="Where to write <subject>/recon_*.png outputs.")
    parser.add_argument("--subjects", default="",
                        help="Comma-separated subject ids (e.g. 1,2,3) or range (e.g. 1-104). "
                             "Default: every subdirectory of --input-root.")
    parser.add_argument("--meas-pattern", default="meas_*.png",
                        help="Glob for raw measurement files inside each subject folder.")
    parser.add_argument("--bit-depth", type=int, default=8,
                        help="Bit depth of the raw captures (8 or 16).")
    parser.add_argument("--scene-size", type=int, default=640,
                        help="Reconstruction output height/width (estimateH/W).")
    parser.add_argument("--color-calib-mat",
                        default=str(REPO_ROOT / "data" / "calibration" /
                                    "prototype1_colorchecker_apr3caps_wiener1em5_affineest.mat"),
                        help="Affine color calibration .mat (used when the preset enables calibration).")
    parser.add_argument("--no-color-calib", action="store_true",
                        help="Disable color calibration even if the preset enables it.")
    parser.add_argument("--output-transform", choices=["tone_gamma", "gamma"], default=None,
                        help="Override the preset output tone mapping.")
    parser.add_argument("--gamma", type=float, default=None,
                        help="Override the preset output gamma.")
    parser.add_argument("--center-shift", default=None, metavar="DY,DX",
                        help="Override the preset crop-center shift, e.g. '0,150'.")
    parser.add_argument("--gpu", default=None,
                        help="CUDA_VISIBLE_DEVICES value, e.g. '0'.")
    return parser.parse_args()


def parse_subjects(spec, input_root):
    if not spec:
        subjects = [d for d in os.listdir(input_root)
                    if os.path.isdir(os.path.join(input_root, d))]
        return sorted(subjects, key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else s))
    if "-" in spec and "," not in spec:
        lo, hi = spec.split("-")
        return [str(i) for i in range(int(lo), int(hi) + 1)]
    return [s.strip() for s in spec.split(",") if s.strip()]


def main():
    args = parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    import torch
    import torchvision.transforms.functional as TVF
    import numpy as np
    import cv2
    import skimage.io
    import scipy.io as sio
    from natsort import natsorted
    from models.recon_models import FlatNet, FlatNetColorCalib, FlatResUNet  # noqa: E402
    import utils as ut  # noqa: E402

    preset = PRESETS[args.preset]
    color_calib = preset["color_calib"] and not args.no_color_calib
    psf_color_calib = preset["psf_color_calib"] and not args.no_color_calib
    output_transform = args.output_transform or preset["output_transform"]
    gamma = args.gamma if args.gamma is not None else preset["gamma"]
    if args.center_shift is not None:
        dy, dx = (int(v) for v in args.center_shift.split(","))
    else:
        dy, dx = preset["center_shift"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Preset: {args.preset} | transform: {output_transform} gamma {gamma} "
          f"| color calib: {color_calib} | center shift: ({dy},{dx})")

    # --- PSF: defines the raw measurement geometry --------------------------
    psf_pad = cv2.imread(args.psf, -1)
    if psf_pad is None:
        sys.exit(f"Could not read PSF: {args.psf}")
    psf_pad = ut.debayer(psf_pad / 65535.0, "rggb")
    meas_h, meas_w = psf_pad.shape[0], psf_pad.shape[1]

    # --- model ---------------------------------------------------------------
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    opt = ckpt["opt"]
    opt.estimateH = args.scene_size
    opt.estimateW = args.scene_size
    opt.raw_proc = False
    opt.psf_path = args.psf

    height, width = opt.estimateH, opt.estimateW
    if opt.binning:
        height = int((1 / opt.bin_factor) * height)
        width = int((1 / opt.bin_factor) * width)

    if opt.arch == "FlatNet":
        if psf_color_calib:
            os.environ.setdefault("LENSLESS_COLOR_CALIB_MAT", args.color_calib_mat)
            pe = FlatNetColorCalib(opt, height, width, 3)
        else:
            pe = FlatNet(opt, height, width, 3)
    elif opt.arch == "FlatResUNet":
        pe = FlatResUNet(opt, height, width, 3)
    else:
        sys.exit(f"Unsupported reconstruction arch in checkpoint: {opt.arch}")

    pe = pe.float().to(device)
    pe.load_state_dict(ckpt["pe_state_dict"])
    pe.eval()
    print(f"Loaded {opt.arch} from {args.checkpoint}")

    affine_est = None
    if color_calib:
        affine_est = sio.loadmat(args.color_calib_mat)["xest"]
        print(f"Color calibration: {args.color_calib_mat}")

    dr = (2 ** args.bit_depth) - 1.0
    crop_h, crop_w = opt.cropHeight, opt.cropWidth
    center = [meas_h // 2 + dy, meas_w // 2 + dx]

    subjects = parse_subjects(args.subjects, args.input_root)
    print(f"Subjects: {len(subjects)}")

    for subj in subjects:
        fold_path = os.path.join(args.input_root, str(subj))
        if not os.path.isdir(fold_path):
            print(f"Skipping missing folder: {fold_path}")
            continue

        out_path = os.path.join(args.output_root, str(subj))
        os.makedirs(out_path, exist_ok=True)

        meas_paths = natsorted(glob.glob(os.path.join(fold_path, args.meas_pattern)))
        print(f"Subject {subj}: {len(meas_paths)} captures")

        for meas_path in meas_paths:
            index = os.path.splitext(os.path.basename(meas_path))[0].split("_")[-1]

            meas = cv2.imread(meas_path, -1) / dr
            meas_rgb = ut.debayer(meas, "rggb")

            if affine_est is not None:
                for c in range(3):
                    meas_rgb[:, :, c] = affine_est[c] * meas_rgb[:, :, c] + affine_est[c + 3]

            meas_t = torch.from_numpy(meas_rgb).permute(2, 0, 1)[None, ::]
            meas_t = TVF.center_crop(meas_t, [crop_h, crop_w])

            with torch.no_grad():
                op = pe(meas_t.float().to(device), center=center)
                if output_transform == "tone_gamma":
                    op = ut.fwd_tone(ut.fwd_gamma(op, gamma))
                else:
                    op = ut.fwd_gamma(op, gamma)
                op_np = op[0, ::].cpu().permute(1, 2, 0).numpy()

            recon_path = os.path.join(out_path, f"recon_{index}.png")
            skimage.io.imsave(recon_path, (op_np * 255.0).astype(np.uint8))

    print("Done.")


if __name__ == "__main__":
    main()
