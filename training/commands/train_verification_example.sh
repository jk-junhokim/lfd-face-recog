#!/usr/bin/env bash
# Single-GPU FlatSENet face-verification training over the lensless forward
# model, initialized from a pretrained FlatNet reconstruction + SENet-50.
#
# Verified to run end-to-end on a single GPU. As with detection, several flags
# are NOT the argparse defaults and must be passed explicitly:
#   --recon_arch FlatNet --freeze_recon
#   --percept_loss LPIPS
#   PSF-matching geometry
#   --senet_path / --file_root_recon + --checkpoint_recon  (initialization)
#
# The recognition dataset (VGGFace2 / IJBC identity images) and MIRFLICKR
# backgrounds are distributed separately. --train_filenames is a VGGFace2-style
# list ("<image_path> _ <identity> _ _ <x> <y> <h> <w>", image_path absolute).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="${ROOT_DIR}/shared:${ROOT_DIR}/inference/resnet-face-pytorch:${ROOT_DIR}/training:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

CKPT_ROOT="${LENSLESS_CHECKPOINT_ROOT:-${ROOT_DIR}/artifacts/checkpoints}"
DATASET_ROOT="${LENSLESS_DATASET_ROOT:-${ROOT_DIR}/artifacts/datasets}/"
PSF="${ROOT_DIR}/data/psf/psf_30cm_flatlens-v1_y16.tiff"

python "${ROOT_DIR}/training/s2_main/main_verification.py" \
  --dataset VGGFace2 --arch FlatSENet --fwmodel SimulateFromReal \
  --recon_arch FlatNet --freeze_recon --percept_loss LPIPS --loadPSF \
  --num_classes 8631 \
  --senet_path        "${CKPT_ROOT}/init_models/senet50/senet50_ft_weight.pkl" \
  --file_root_recon   "${CKPT_ROOT}" \
  --checkpoint_recon  "<flatnet_recon_experiment>" --modelName best.tar \
  --dataset_root "${DATASET_ROOT}" \
  --train_filenames "${ROOT_DIR}/data/file_lists/train_lists/<vggface2_train_list>.txt" \
  --val_filenames   "${ROOT_DIR}/data/file_lists/train_lists/<vggface2_val_list>.txt" \
  --train_bg_filenames "${ROOT_DIR}/data/file_lists/mirflickr25k_train.txt" \
  --val_bg_filenames   "${ROOT_DIR}/data/file_lists/mirflickr25k_val.txt" \
  --psf_path "${PSF}" \
  --fullH 2120 --fullW 2324 --cropHeight 1500 --cropWidth 2000 \
  --sceneH 700 --sceneW 700 --estimateH 640 --estimateW 640 \
  --numEpoch 60 --epoch_iters 1000 --val_epoch_iters 50 --batchSize 4 --num_workers 8 \
  --save_root "${LENSLESS_SAVE_ROOT:-${ROOT_DIR}/artifacts/runs}/" \
  --saveModelRoot flatsenet_verification_example --gpu 0
