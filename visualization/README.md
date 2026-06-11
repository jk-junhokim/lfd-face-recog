# Visualization

Plotting of ROC curves, comparison figures, and final paper plots from the
metric pickles produced by the evaluation scripts.

## Structure

- `notebooks/` — interactive Jupyter notebooks (recommended): render the
  verification/detection figures inline. Outputs are stripped; set the
  `PATH_TO/...` placeholders at the top of each notebook to your results
  directories before running.
  - `vis_verification_flatface_results.ipynb` — FlatFace ROC comparisons
  - `vis_verification_lfw_results.ipynb` — LFW simulation/lensed ROC curves
  - `vis_verification_lfw_diffuser_results.ipynb` — DiffuserCam LFW ROC curves
  - `vis_detection_fddb_results.ipynb` — FDDB detection precision-recall plots
- `scripts/` — non-interactive script versions of the same figures
  (same `PATH_TO/...` placeholders).
- `final_tables/table_2_5_6/plots_5fold_complete/` — final figure assets used
  in the paper (5-fold ROC plots).

## Inputs

All plots read the `.pkl` metric files written by:

- `experiments/scripts/final_tables/eval_final_tables.py` / `eval_5fold.py`
- `experiments/scripts/real_to_standard/eval_real_to_standard.py`
- `inference/s5_verification_evaluation/eval_lfw.py`

By default those land under `LENSLESS_ROC_ROOT` (see top-level README).
