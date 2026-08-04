#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="${ROOT_DIR}/shared:${ROOT_DIR}/inference/resnet-face-pytorch:${PYTHONPATH:-}"

# Optional env overrides:
#   LENSLESS_DATASET_EVAL_ROOT, LENSLESS_DETECT_MODEL_ROOT,
#   LENSLESS_RECOG_MODEL_ROOT, LENSLESS_ROC_ROOT

python "${ROOT_DIR}/inference/s5_verification_evaluation/eval_verification_sim.py" \
  --experiment_name "prototype1_sim_final" \
  --dataset_path "${LENSLESS_LFW_PATH:-${ROOT_DIR}/artifacts/datasets/lfw-deepfunneled}" \
  --file_ext "jpg" \
  --checkpoint_detect_name "sim_flatrcnn_prototype2_v100" \
  --checkpoint_recog_name "sim_flatsenet_prototype2_v100_ijbcsmall" \
  --fold 0 \
  --batch_size 4 \
  --num_workers 8
