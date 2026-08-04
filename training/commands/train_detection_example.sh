#!/usr/bin/env bash
# Single-GPU FlatRCNN face-detection training over the lensless forward model.
#
# Verified to run end-to-end on a single GPU. The flags below are the ones the
# released checkpoints were trained with; several are NOT the argparse defaults
# and must be passed explicitly:
#   --recon_arch FlatNet --freeze_recon   (train detector over a frozen recon)
#   --percept_loss LPIPS                  (the VGG path assumes grayscale input)
#   PSF-matching geometry                 (defaults are for a downsampled PSF)
#
# Datasets (WIDER FACE images + .mat annotations, MIRFLICKR backgrounds) are
# distributed separately; point --dataset_root at the root that holds
# WiderFace/ and MIRFLICKR/ and use the released lists under data/file_lists/.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="${ROOT_DIR}/shared:${ROOT_DIR}/inference/resnet-face-pytorch:${ROOT_DIR}/training:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

DATASET_ROOT="${LENSLESS_DATASET_ROOT:-${ROOT_DIR}/artifacts/datasets}/"
PSF="${ROOT_DIR}/data/psf/psf_30cm_flatlens-v3_y16.tiff"

python "${ROOT_DIR}/training/s2_main/main_detection.py" \
  --dataset WIDER --arch FlatRCNN --fwmodel SimulateFromReal \
  --recon_arch FlatNet --freeze_recon --percept_loss LPIPS --loadPSF \
  --dataset_root "${DATASET_ROOT}" \
  --train_filenames    "${ROOT_DIR}/data/file_lists/train_lists/train_image_WF_wFace_allSize.txt" \
  --train_annot_filenames "${ROOT_DIR}/data/file_lists/train_lists/train_annot_WF_wFace_allSize.txt" \
  --train_bg_filenames "${ROOT_DIR}/data/file_lists/mirflickr25k_train.txt" \
  --val_filenames      "${ROOT_DIR}/data/file_lists/train_lists/val_image_WF_wFace_allSize.txt" \
  --val_annot_filenames "${ROOT_DIR}/data/file_lists/train_lists/val_annot_WF_wFace_allSize.txt" \
  --val_bg_filenames   "${ROOT_DIR}/data/file_lists/mirflickr25k_val.txt" \
  --psf_path "${PSF}" \
  --fullH 2120 --fullW 2324 --cropHeight 1500 --cropWidth 2000 \
  --sceneH 700 --sceneW 700 --estimateH 640 --estimateW 640 \
  --numEpoch 60 --epoch_iters 1000 --val_epoch_iters 50 --batchSize 4 --num_workers 8 \
  --save_root "${LENSLESS_SAVE_ROOT:-${ROOT_DIR}/artifacts/runs}/" \
  --saveModelRoot flatrcnn_detection_example --gpu 0
