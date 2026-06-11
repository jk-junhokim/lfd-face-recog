#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="${ROOT_DIR}/shared:${ROOT_DIR}/inference/resnet-face-pytorch:${PYTHONPATH:-}"

# Lensed baseline against diffuser reconstruction + detection stack.
python "${ROOT_DIR}/inference/s5_verification_evaluation/eval_verification_custom.py" \
  --experiment_name "lensed_baseline_final" \
  --dataset_path "${LENSLESS_LFW_PATH:-${ROOT_DIR}/artifacts/datasets/lfw-deepfunneled}" \
  --file_ext "jpg" \
  --checkpoint_recon_name "sim_flatnet_diffuser_recon_v3_train_repeat_psf" \
  --checkpoint_detect_name "sim_flatrcnn_diffuser_detection_scratch_v1" \
  --checkpoint_recog_name "clean_faces_FlatSENet" \
  --fwmodel "SimulateFromReal" \
  --multimodel \
  --fold 0 \
  --batch_size 2 \
  --num_workers 8 \
  --cropHeight 1500 \
  --cropWidth 2000 \
  --sceneH 700 \
  --sceneW 700 \
  --fullH 2120 \
  --fullW 2324 \
  --estimateH 640 \
  --estimateW 640 \
  --tm_gamma_ip 3.5 \
  --tm_gamma_op 3.5
