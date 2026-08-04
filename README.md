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

Install PyTorch **first**, matching your NVIDIA driver (a wheel built for a
newer CUDA toolkit than the driver imports fine but silently falls back to CPU).
Pick the right index from [pytorch.org](https://pytorch.org); the pipeline was
validated on `torch 2.0.1+cu117`.

```bash
conda create -n lfd-lensless python=3.10 -y
conda activate lfd-lensless

# 1. PyTorch (CUDA-matched). Example for CUDA 11.7:
pip install torch==2.0.1 torchvision --index-url https://download.pytorch.org/whl/cu117
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__)"

# 2. Everything else:
conda env update -n lfd-lensless -f environment.yml
```

Table 3 (image quality) additionally needs `dreamsim` and
`pip install git+https://github.com/S-aiueo32/contextual_loss_pytorch.git`.

## Data and Checkpoints

The repository contains everything except three items, which are distributed
separately for size/privacy and located via environment variables:

| Item | Env var | Notes |
|---|---|---|
| LFD (FlatFace) dataset | `LENSLESS_DATASET_ROOT` | request via project page |
| Model checkpoints (one folder) | `LENSLESS_CHECKPOINT_ROOT` | ~10 GB; see manifest below |
| Third-party datasets (LFW, WIDER FACE, MIRFLICKR, VGGFace2/IJBC) | `LENSLESS_DATASET_ROOT` | public; see [`data/README.md`](data/README.md) |

```bash
export LENSLESS_DATASET_ROOT=/path/to/lfd_data        # holds the LFD dataset + LFW etc.
export LENSLESS_CHECKPOINT_ROOT=/path/to/checkpoints  # the single checkpoint folder
```

Keep the checkpoint folder next to the dataset for easy navigation. All
checkpoints resolve from the one `LENSLESS_CHECKPOINT_ROOT` folder (recon,
detect and recog roots all default to it). PSFs (`data/psf/`) and file lists
(`data/file_lists/`) ship in the repo; PSF paths baked into checkpoints fall
back automatically to the bundled tiffs
(`shared/utils.py:resolve_psf_path`), so no manual path edits are needed.

### LFD dataset layout

The released dataset (`LFD_Final_Dataset`, ~139 GB) is organised per prototype
and per modality; see its own `README.md` for the full description.

```
$LENSLESS_DATASET_ROOT/
  proto1/{meas,recon,webcam}/<id>/*.png   # 104 subjects, 103 / 5.9 / 7.9 GB
  proto2/{meas,recon}/<id>/*.png          #   7 subjects,  12 / 0.35 GB
  binary_cam/{meas,recon}/<id>/*.png      #   4 subjects, 9.3 / 0.21 GB
```

Folder names here map onto the identifiers the code uses. Subject ids are
per-prototype and do not correspond across prototypes.

| Dataset folder | Code `--preset` / `--eval-set` / pair files | PSF |
|---|---|---|
| `proto1`     | `prototype1` | `psf_30cm_flatlens-v2_y16.tiff` (+ color calib) |
| `proto2`     | `prototype2` | `psf_30cm_flatlens-v1_y16.tiff` |
| `binary_cam` | `mla`        | `psf_mla.tiff` |

Two caveats when reproducing the tables:

- Only `proto1` has lensed (webcam) references, so the oracle, real-to-standard
  and image-quality evaluations are `proto1`-only.
- The release ships full-frame images. `eval_5fold.py` and
  `eval_final_tables.py` expect **cropped detected faces** in `--file-root`,
  not `proto1/recon`; generate them once with
  `data/split_generation/generate_annotations.py` and the detector checkpoint.

Pair files under `data/file_lists/evaluations/` store paths relative to a
modality root (`70/meas_122.png`), so the same pair file works against
`proto1/meas` or `proto1/recon`.

### Checkpoint folder layout

Place each checkpoint in its own subfolder named exactly as referenced by the
code (the loaded file is shown):

```
$LENSLESS_CHECKPOINT_ROOT/
  init_models/senet50/senet50_ft_weight.pkl  # SENet-50 init (also senet50_scratch_weight.pkl)
  # reconstruction (FlatNet)
  <flatnet_recon_experiment>/best.tar
  # detection (FlatRCNN)
  <flatrcnn_detect_experiment>/best.tar
  # recognition (FlatSENet) — verification / 5-fold / final tables
  lensed_senet_vggf2_from_scratch_v100/best.tar
  flatface_senet_60idsfull_finetuned_from_lensed_v100/best.tar
  prototype1_senet_vggf2_from_lensed_v303/latestEpoch_59.tar
  prototype2_senet_vggf2_from_lensed_v303/latestEpoch_56.tar
  jasper_v100/latestEpoch_49.tar
  jasper_v101_flatnetrecons/best.tar
  mla_v100/latestEpoch_59.tar
```

> Subfolder names must match the `--variant`/registry entries in `experiments/`
> and the command templates; override any individual one with the script's
> `--checkpoint-*` flags.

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

Both entry points support multi-GPU DDP training and resume from checkpoints.
Several flags are required and are **not** the argparse defaults (frozen recon,
LPIPS perceptual loss, PSF-matching geometry) — use the runnable templates
`training/commands/train_{detection,verification}_example.sh`, documented in
[`training/commands/README.md`](training/commands/README.md).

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
    --file-root $LENSLESS_DATASET_EVAL_ROOT/proto1_detected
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
