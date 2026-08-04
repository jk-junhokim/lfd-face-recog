# Experiments

Command-line evaluation scripts reproducing the paper tables. Model selection
is explicit through `--variant` flags — no code editing required to switch
between the published models.

All scripts resolve checkpoints against `LENSLESS_RECOG_MODEL_ROOT`, which
defaults to the single `LENSLESS_CHECKPOINT_ROOT` folder (see the top-level
README), and save ROC metric pickles under `LENSLESS_ROC_ROOT` for the
visualization stage.

## Final tables — single split (`scripts/final_tables/eval_final_tables.py`)

Verification AUC of one model variant on one evaluation set:

```bash
python experiments/scripts/final_tables/eval_final_tables.py \
    --eval-set prototype1 --eval-type hard --variant lfd \
    --file-root $LENSLESS_DATASET_EVAL_ROOT/flatface_detected_104
```

- `--eval-set` `prototype1` (prototype1), `prototype2`, `mla`
- `--eval-type` pair file name (`complete`, `easy`, `hard`, `indoor`, `outdoor`, ...)
- `--variant` `lfd`, `simulated`, `standard`, `fcfd-flatnet`, `fcfd-closed`
- `--checkpoint` overrides the built-in registry for ablations

## Final tables — 5-fold protocol (`scripts/final_tables/eval_5fold.py`)

The published headline numbers (mean ± std AUC over the released 5-fold
splits), all three variants in one run, with the mean-ROC band figure:

```bash
python experiments/scripts/final_tables/eval_5fold.py \
    --eval-set prototype1 --eval-type complete \
    --file-root $LENSLESS_DATASET_EVAL_ROOT/flatface_detected_104
```

- `--eval-set` `prototype1` or `prototype2`. This selects the 5-fold splits
  (`<eval-set>_5folds/`), the prototype-specific simulated checkpoint, and the
  prototype-specific standard-baseline SENet weights (prototype1 →
  `senet50_ft_weight.pkl`, prototype2 → `senet50_scratch_weight.pkl`).
- `--eval-type` one of `complete`, `easy` (indoor-easy), `indoor` (indoor-all),
  `outdoor`, `hard`.

## Oracle upper bound — webcam/lensed pairs (`scripts/final_tables/eval_oracle_webcam.py`)

Best-case "if you had a normal camera" upper bound: the standard detector +
recognizer run on the clean **webcam (lensed)** image of each face, over the
*same* 5-fold pair splits as `eval_5fold.py` (directly comparable to the
standard/simulated/LFD rows):

```bash
python experiments/scripts/final_tables/eval_oracle_webcam.py \
    --eval-set prototype1 --eval-type complete \
    --file-root $LENSLESS_DATASET_ROOT/webcam_104
```

## Real-to-standard gap (`scripts/real_to_standard/eval_real_to_standard.py`)

Cross-domain verification: lensless reconstruction matched against the lensed
webcam image of the same session:

```bash
python experiments/scripts/real_to_standard/eval_real_to_standard.py \
    --eval-set flatface --eval-type easy --variant lfd \
    --lensless-root $LENSLESS_DATASET_EVAL_ROOT/flatface_detected_104 \
    --standard-root $LENSLESS_DATASET_EVAL_ROOT/webcam_detected_104
```

`--eval-set jasper` runs the FCFD comparison data with its zero-padded
filename scheme (`--variant fcfd-flatnet|fcfd-closed|standard`).

## Image quality (`scripts/image_quality/eval_image_similarity.py`)

Perceptual similarity (CX / LPIPS / DreamSim) between reconstructions and
lensed references (paper Table 3). Requires the extra packages `lpips`,
`dreamsim`, and `contextual_loss`:

```bash
python experiments/scripts/image_quality/eval_image_similarity.py \
    --naming lfd \
    --recon-root $LENSLESS_DATASET_EVAL_ROOT/flatface_detected_104 \
    --standard-root $LENSLESS_DATASET_EVAL_ROOT/webcam_detected_104 \
    --pairs-file data/file_lists/evaluations/flatface/easy.txt
```

## Attribute evaluation (`attribute_evaluation/`)

Per-attribute verification AUC (rebuttal analysis):

1. `generate_attribute_eval_sets.py` — build per-attribute pair files from an
   attribute → subject-id map (template: `attribute_id_map_template.json`;
   the filled map contains participant metadata and is not committed).
2. `run_attribute_eval.py` — evaluate every attribute pair file.
3. `compile_attribute_table.py` — aggregate results into the markdown tables
   under `reports/`.
