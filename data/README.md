# Data Preparation

All data preparation steps are command-line scripts. The PSF calibration tiffs
ship with the repo under `data/psf/`; the raw capture data and trained model
checkpoints are distributed separately — see the data access section of the
top-level README.

## Pipeline Overview

Raw captures flow through four steps before training/evaluation:

```
raw session captures (named per participant)
  └─ 1. reindex_captures.py        → numbered dataset  <root>/flatface_104/<id>/meas_*.png
       └─ 2. generate_reconstructions.py → reconstructed faces <root>/.../recon_*.png
       └─ 3. generate_annotations.py     → training annotation txts (file_lists/train_lists)
       └─ 4. generate_verification_pairs.py / split_5folds.py
                                         → evaluation pair files (file_lists/evaluations)
```

The txt files released under `file_lists/` are the canonical lists used for
the paper results; the scripts here regenerate them from raw data.

## 1. Reindex raw captures (`list_generation/reindex_captures.py`)

Merges per-participant indoor/outdoor capture folders into an anonymized,
numbered dataset. The participant-name → subject-id mapping is loaded from an
external JSON file that is **never committed** (see
`list_generation/subject_map_template.json`).

```bash
python data/list_generation/reindex_captures.py \
    --indoor-root <captures>/data_captures_indoor \
    --outdoor-root <captures>/data_captures_outdoor \
    --output-root $LENSLESS_DATASET_ROOT/flatface_104 \
    --subject-map subject_map.json \
    --prefix meas --expected-count 188

# webcam (lensed reference) images from the same sessions
python data/list_generation/reindex_captures.py ... --prefix webcam

# prototype2 / MLA sessions captured as .tiff
python data/list_generation/reindex_captures.py ... --convert-tiff
```

## 2. Reconstruct faces (`list_generation/generate_reconstructions.py`)

Runs a trained FlatNet over every raw measurement and writes tone-mapped
reconstructions. Presets pin the exact settings used for each prototype:

| Preset       | PSF                             | Color calib | Output mapping     | Center shift       |
|--------------|---------------------------------|-------------|--------------------|--------------------|
| `prototype1` | `psf_30cm_flatlens-v2_y16.tiff` | yes         | tone curve + γ=1.6 | none               |
| `prototype2` | `psf_30cm_flatlens-v1_y16.tiff` | no          | γ=1.3              | none               |
| `mla`        | `psf_mla.tiff`                  | no          | γ=1.3              | +150 px horizontal |

```bash
python data/list_generation/generate_reconstructions.py \
    --preset prototype1 \
    --checkpoint $LENSLESS_RECON_MODEL_ROOT/<flatnet_prototype1_experiment>/best.tar \
    --psf data/psf/psf_30cm_flatlens-v2_y16.tiff \
    --input-root $LENSLESS_DATASET_ROOT/flatface_104 \
    --output-root $LENSLESS_DATASET_ROOT/flatface_fnrecons_colorcalib
```

The prototype1 color calibration matrix ships with this repository:
`data/calibration/prototype1_colorchecker_apr3caps_wiener1em5_affineest.mat`.

## 3. Detect faces / training annotations (`split_generation/generate_annotations.py`)

Runs a trained FlatRCNN detector over the dataset and writes annotation rows
(`path,detect,x,y,h,w`) used as training lists.

```bash
python data/split_generation/generate_annotations.py \
    --detect-checkpoint $LENSLESS_DETECT_MODEL_ROOT/<flatrcnn_prototype1_experiment>/best.tar \
    --psf data/psf/psf_30cm_flatlens-v2_y16.tiff \
    --dataset-root $LENSLESS_DATASET_ROOT/flatface_104 \
    --subjects 1-30,75-104 \
    --output data/file_lists/train_lists/flatface60ids_annots.txt

# lensed webcam captures use --webcam (RGB input, no debayering)
```

## 4. Verification pair files (`split_generation/`)

`generate_verification_pairs.py` builds balanced positive/negative pair files
over a capture-index category of the 188-captures-per-subject session layout
(`complete`, `easy`, `hard`, `indoor`, `outdoor`, ...):

```bash
python data/split_generation/generate_verification_pairs.py \
    --category hard --test-subjects 31-74 \
    --output data/file_lists/evaluations/prototype1/hard.txt
```

`split_5folds.py` divides a pair file into non-overlapping folds for the
5-fold evaluation protocol:

```bash
python data/split_generation/split_5folds.py \
    --source data/file_lists/evaluations/prototype1/complete.txt \
    --out-dir data/file_lists/evaluations/prototype1_5folds/complete
```

`split_train_val.py` performs the random 80/20 train/val split of an
annotation list:

```bash
python data/split_generation/split_train_val.py \
    --input data/file_lists/jasperTrain_webcam/webcam60ids_annots.txt \
    --train-out data/file_lists/jasperTrain_webcam/webcam60ids_train.txt \
    --val-out data/file_lists/jasperTrain_webcam/webcam60ids_val.txt
```

## Released file lists (`file_lists/`)

- `train_lists/` — training image/annotation lists (WIDER FACE based detection
  lists and FlatFace annotation lists).
- `evaluations/` — verification pair files per evaluation set
  (`prototype1/complete|easy|hard|indoor|outdoor.txt`,
  `prototype1_5folds/complete/fold_*.txt`, jasper/MLA variants, rebuttal sets).
- `mirflickr25k_*.txt` — background image lists for simulation augmentation.

## Notebook → script mapping

The original research notebooks were replaced by the scripts above:

| Original notebook(s)                              | Script |
|---------------------------------------------------|--------|
| `gen_fnrecons_{prototype2,prototype1,mla,*newproto}.ipynb` | `list_generation/generate_reconstructions.py` |
| `reindex_{prototype2,prototype1,prototype1_webcam}.ipynb`      | `list_generation/reindex_captures.py` |
| `extract_bboxes*.ipynb`, `save_bboxes.ipynb`, `split_*_detect.ipynb` | `split_generation/generate_annotations.py` |
| `split_flatface_*.ipynb`, `split_jasper*.ipynb`, `split_mla*.ipynb` (pair halves) | `split_generation/generate_verification_pairs.py` |
| `split_prototype1_complete_5folds.ipynb`            | `split_generation/split_5folds.py` |
