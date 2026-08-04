# Canonical Training/Eval Commands

These are curated runnable templates selected from earlier exec scripts after
reviewing version notes and script behavior.

## Files

Training:
- `train_detection_example.sh`
  - Single-GPU FlatRCNN detection training (`main_detection.py`). Verified to run.
- `train_verification_example.sh`
  - Single-GPU FlatSENet verification training (`main_verification.py`). Verified to run.

Evaluation:
- `eval_prototype1_sim_final.sh`
  - Simulated prototype1-style verification (`eval_verification_sim.py`).
- `eval_diffuser_custom_final.sh`
  - Diffuser custom verification configuration (`eval_verification_custom.py`).
- `eval_lensed_baseline_final.sh`
  - Lensed baseline configuration against diffuser reconstruction/detection.

## Required (non-default) training flags

The released checkpoints were trained with several flags that are **not** the
`argparse` defaults; passing the defaults will crash or misconfigure training.
The example scripts above already set them:

- `--recon_arch FlatNet --freeze_recon` — train the detector/recognizer over a
  frozen FlatNet reconstruction (the default empty `recon_arch` + trainable
  recon leaves the optimizer unset).
- `--percept_loss LPIPS` — the `VGG` perceptual-loss path assumes a grayscale
  input and fails on the RGB reconstruction.
- PSF-matching geometry: `--fullH 2120 --fullW 2324 --cropHeight 1500
  --cropWidth 2000 --sceneH 700 --sceneW 700 --estimateH 640 --estimateW 640`
  (the argparse defaults are sized for a downsampled PSF and do not match the
  bundled full-resolution PSF tiffs).
- `--loadPSF` and `--psf_path data/psf/<prototype psf>.tiff`.

Single-GPU is selected with `CUDA_VISIBLE_DEVICES=<id>` + `--gpu 0`.

## Notes

- Paths are now environment-driven through defaults in `release_tools/paths.py`.
- You can override dataset/model roots with:
  - `LENSLESS_ARTIFACTS_ROOT`
  - `LENSLESS_MODEL_ROOT`
  - `LENSLESS_DATASET_ROOT`
  - `LENSLESS_DATASET_EVAL_ROOT`
  - `LENSLESS_RECON_MODEL_ROOT`
  - `LENSLESS_DETECT_MODEL_ROOT`
  - `LENSLESS_RECOG_MODEL_ROOT`
  - `LENSLESS_ROC_ROOT`
