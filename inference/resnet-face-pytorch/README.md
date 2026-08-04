# resnet-face-pytorch (vendored subset)

Minimal subset of [AruniRC/resnet-face-pytorch](https://github.com/AruniRC/resnet-face-pytorch)
used by the verification evaluations in `inference/s5_verification_evaluation/`:

- `models.py` — ResNet face recognition architectures
- `data_loader.py`, `utils_lfw.py`, `config.py` — LFW pair loading helpers
- `lfw/data/pairs.txt`, `lfw/data/pairsDevTest.txt` — standard LFW verification pairs

The original training scripts (Python 2) were removed; refer to the upstream
repository for them.
