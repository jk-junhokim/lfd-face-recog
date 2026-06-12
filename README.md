# LFD: Enabling Real-World Lensless Face Recognition with a Large-Scale Dataset

**[ICCP 2026]** &nbsp;|&nbsp; [Project Page](https://jk-junhokim.github.io/lfd_lensless_face_recog/) &nbsp;|&nbsp; [Paper](#) &nbsp;|&nbsp; [Dataset Request](#)

> Junho Kim, Salman S. Khan, Sara Wan, Tomi Kuye, Ashok Veeraraghavan  
> Rice University ECE Department

Code release for the LFD project: a large-scale real-world lensless face dataset
paired with a full pipeline for face detection and verification directly from lensless
camera captures. A FlatNet-style reconstruction network, a FlatRCNN face
detector, and a SENet-based recognition model are trained end-to-end over a
differentiable lensless imaging forward model, then finetuned and evaluated
on real prototype captures (LFD dataset: 21,080 images across 3 lensless devices,
104+ subjects, indoor/outdoor conditions).

This repository contains everything needed to reproduce the paper pipeline:

- data preparation (capture reindexing, reconstruction, annotations, splits)
- training (detection and verification)
- inference and evaluation (LFW, FlatFace, real-to-standard, attributes)
- visualization of all paper figures

## Repository Layout

| Folder | Contents |
|---|---|
| `data/` | data-prep scripts (`list_generation/`, `split_generation/`), released file lists (`file_lists/`), calibration data |
| `training/` | training entry points (`s2_main/`), DDP workers (`s3_main_worker/`), trainers (`s4_trainer/`), command templates (`commands/`) |
| `inference/` | verification/LFW evaluation runners (`s5_verification_evaluation/`), auxiliary recognition code (`resnet-face-pytorch/`) |
| `experiments/` | paper-table evaluation CLIs (final tables, 5-fold, real-to-standard, image quality, attributes) |
| `visualization/` | figure notebooks and scripts, final figure assets |
| `shared/` | model architectures (`shared/models/`), data loaders, losses, utilities |
| `release_tools/` | path/logging helpers used by the entry points |
| `tools/` | maintenance scripts |

## Setup

```bash
conda env create -f environment.yml
conda activate lfd-lensless
```

or manually:

```bash
conda create -n lfd-lensless python=3.10 -y
conda activate lfd-lensless
pip install torch torchvision numpy scipy scikit-learn scikit-image \
    opencv-python matplotlib tqdm tensorboard pytz lpips natsort jupyter
```

The image-quality experiment (Table 3) additionally needs:

```bash
pip install dreamsim
pip install git+https://github.com/S-aiueo32/contextual_loss_pytorch.git
```

## Data and Model Access

The FlatFace capture dataset (raw lensless measurements, reconstructions,
lensed reference images), PSF calibration files, and trained model
checkpoints are distributed separately for privacy and size reasons.

> **Request access through the project page: [link coming soon]**

Participant-identifying files (`subject_map.json`, attribute maps) are never
part of this repository; only templates are committed.

After receiving the data, point the code at it with environment variables
(defaults resolve to `./artifacts/` inside the repo):

```bash
export LENSLESS_ARTIFACTS_ROOT=/path/to/artifacts      # base for everything below
export LENSLESS_MODEL_ROOT=$LENSLESS_ARTIFACTS_ROOT/models
export LENSLESS_DATASET_ROOT=$LENSLESS_ARTIFACTS_ROOT/datasets
export LENSLESS_DATASET_EVAL_ROOT=$LENSLESS_DATASET_ROOT
export LENSLESS_RECON_MODEL_ROOT=$LENSLESS_MODEL_ROOT/recon
export LENSLESS_DETECT_MODEL_ROOT=$LENSLESS_MODEL_ROOT/detect
export LENSLESS_RECOG_MODEL_ROOT=$LENSLESS_MODEL_ROOT/recog
export LENSLESS_ROC_ROOT=$LENSLESS_ARTIFACTS_ROOT/recon_evals
export LENSLESS_SAVE_ROOT=$LENSLESS_ARTIFACTS_ROOT/runs
```

## Pipeline

### 1. Data preparation (`data/`)

Reindex raw captures, reconstruct faces, generate annotations and
verification splits. Full instructions: [`data/README.md`](data/README.md).

```bash
python data/list_generation/reindex_captures.py --help
python data/list_generation/generate_reconstructions.py --help
python data/split_generation/generate_annotations.py --help
python data/split_generation/generate_verification_pairs.py --help
python data/split_generation/split_5folds.py --help
```

The released txt lists under `data/file_lists/` are the canonical training
lists and evaluation pair files used for the paper.

### 2. Training (`training/`)

```bash
# face detection (FlatRCNN over the lensless forward model)
python training/s2_main/main_detection.py --help

# face verification (FlatSENet recognition)
python training/s2_main/main_verification.py --help
```

Both entry points support multi-GPU DDP training and resume from
checkpoints; defaults resolve through the environment variables above.
Curated runnable command templates: `training/commands/*.sh`.

### 3. Inference / verification evaluation (`inference/`)

```bash
python inference/s5_verification_evaluation/eval_lfw.py --help
python inference/s5_verification_evaluation/eval_verification_custom.py --help
python inference/s5_verification_evaluation/eval_verification_sim.py --help
```

### 4. Paper experiments (`experiments/`)

All experiment evaluations are CLI scripts with explicit `--variant`
model selection (lfd / simulated / standard / fcfd-*). Full instructions:
[`experiments/README.md`](experiments/README.md).

```bash
# headline 5-fold verification numbers
python experiments/scripts/final_tables/eval_5fold.py \
    --eval-type complete \
    --file-root $LENSLESS_DATASET_EVAL_ROOT/flatface_detected_104
```

### 5. Visualization (`visualization/`)

Figure notebooks (recommended) and script equivalents render ROC curves and
comparison plots from the metric pickles produced in steps 3-4. See
[`visualization/README.md`](visualization/README.md).

## Privacy

The FlatFace dataset contains identifiable face images of consenting study
participants. Files mapping participant names or attributes to subject ids
are intentionally excluded from this repository and from the public dataset
distribution. Do not redistribute the dataset or attempt to re-identify
participants.

## Citation

```bibtex
@inproceedings{kim2026lfd,
  author    = {Kim, Junho and Khan, Salman S. and Wan, Sara and Kuye, Tomi and Veeraraghavan, Ashok},
  title     = {{LFD}: Enabling Real-World Lensless Face Recognition with a Large-Scale Dataset},
  booktitle = {Proceedings of the IEEE International Conference on Computational Photography (ICCP)},
  year      = {2026},
}
```
