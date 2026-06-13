# LFD: Enabling Real-World Lensless Face Recognition with a Large-Scale Dataset

**[ICCP 2026]**
&nbsp;|&nbsp; [Project Page](https://jk-junhokim.github.io/lfd_lensless_face_recog/)
&nbsp;|&nbsp; [Paper](#)
&nbsp;|&nbsp; [Dataset Request](#)

> Junho Kim, Salman S. Khan, Sara Wan, Tomi Kuye, Ashok Veeraraghavan
> Rice University ECE Department

A lensless camera replaces the lens with a thin phase mask, so its raw captures
are blurry multiplexed measurements rather than photographs. **LFD** studies
face detection and verification performed *directly* from such lensless
captures, and releases a large-scale real-world dataset to support it.

<p align="center"><i>21,080 images · 3 lensless prototypes · 104+ subjects · indoor & outdoor</i></p>

## Highlights

- **LFD dataset** — real lensless measurements with paired lensed reference
  images, across multiple prototype devices, subjects, and capture conditions.
- **Full pipeline** — a FlatNet-style reconstruction network, a FlatRCNN face
  detector, and a SENet-based recognizer trained end-to-end over a
  differentiable lensless forward model, then finetuned on real captures.
- **Reproducible evaluations** — the published verification tables (5-fold
  protocol, per-prototype) and the standard/lensed oracle upper bound.

## Dataset & Code Access

The dataset (raw measurements, reconstructions, lensed references), PSF
calibration files, and trained checkpoints are distributed separately for
privacy and size reasons. **Request access via the
[project page](https://jk-junhokim.github.io/lfd_lensless_face_recog/).**

The full code release — data preparation, training, inference, and the
paper-table evaluations — accompanies this project. Please check the project
page for the latest release status.

## Privacy

The dataset contains identifiable face images of consenting study participants.
Files mapping participant names or attributes to subject ids are never part of
this repository or the public distribution. Do not redistribute the dataset or
attempt to re-identify participants.

## Citation

```bibtex
@inproceedings{kim2026lfd,
  author    = {Kim, Junho and Khan, Salman S. and Wan, Sara and Kuye, Tomi and Veeraraghavan, Ashok},
  title     = {{LFD}: Enabling Real-World Lensless Face Recognition with a Large-Scale Dataset},
  booktitle = {Proceedings of the IEEE International Conference on Computational Photography (ICCP)},
  year      = {2026},
}
```
