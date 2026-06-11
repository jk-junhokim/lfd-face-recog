# Canonical Training/Eval Commands

These are curated runnable templates selected from earlier exec scripts after
reviewing version notes and script behavior.

## Files

- `eval_proto2_sim_final.sh`
  - Simulated proto2-style verification (`eval_verification_sim.py`).
- `eval_diffuser_custom_final.sh`
  - Diffuser custom verification configuration (`eval_verification_custom.py`).
- `eval_lensed_baseline_final.sh`
  - Lensed baseline configuration against diffuser reconstruction/detection.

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
