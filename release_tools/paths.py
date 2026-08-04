import os
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PathDefaults:
    model_root: str
    save_root: str
    dataset_root: str
    dataset_eval_root: str
    recon_model_root: str
    detect_model_root: str
    recog_model_root: str
    roc_root: str
    train_bg_filenames: str
    val_bg_filenames: str
    train_image_filenames: str
    val_image_filenames: str
    train_annot_filenames: str
    val_annot_filenames: str


def _resolve_repo_root(start_file):
    root = Path(start_file).resolve().parent
    while root != root.parent:
        has_training = (root / "training").is_dir() or (root / "train").is_dir()
        if (root / "shared").is_dir() and has_training:
            return root
        root = root.parent
    raise RuntimeError("Could not resolve repository root from script location.")


def bootstrap_paths(start_file, include_resnet=False):
    """Add repo and shared directories to sys.path for stable imports."""
    repo_root = _resolve_repo_root(start_file)
    candidates = [repo_root, repo_root / "shared"]
    if include_resnet:
        candidates.append(repo_root / "inference" / "resnet-face-pytorch")
    # Insert in reverse so the final sys.path order matches `candidates`:
    # `shared/` must precede `resnet-face-pytorch/`, whose top-level `models.py`
    # would otherwise shadow the `shared/models/` package.
    for path in reversed(candidates):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
    return repo_root


def make_path_defaults(repo_root):
    """Build portable default paths; values can be overridden with env vars."""
    artifacts_root = os.getenv("LENSLESS_ARTIFACTS_ROOT", str(repo_root / "artifacts"))
    save_root = os.getenv("LENSLESS_SAVE_ROOT", os.path.join(artifacts_root, "runs"))
    dataset_root = os.getenv("LENSLESS_DATASET_ROOT", os.path.join(artifacts_root, "datasets"))
    dataset_eval_root = os.getenv("LENSLESS_DATASET_EVAL_ROOT", dataset_root)

    # All released checkpoints live in one folder (see README "Checkpoints").
    # model_root and the per-task roots default to it; override individually if
    # you keep recon/detect/recog checkpoints in separate locations.
    checkpoint_root = os.getenv("LENSLESS_CHECKPOINT_ROOT",
                                os.getenv("LENSLESS_MODEL_ROOT",
                                          os.path.join(artifacts_root, "checkpoints")))
    model_root = checkpoint_root
    recon_model_root = os.getenv("LENSLESS_RECON_MODEL_ROOT", checkpoint_root)
    detect_model_root = os.getenv("LENSLESS_DETECT_MODEL_ROOT", checkpoint_root)
    recog_model_root = os.getenv("LENSLESS_RECOG_MODEL_ROOT", checkpoint_root)
    roc_root = os.getenv("LENSLESS_ROC_ROOT", os.path.join(artifacts_root, "recon_evals"))

    filenames_root = repo_root / "data" / "file_lists"
    salman_lists = filenames_root / "train_lists"

    return PathDefaults(
        model_root=model_root,
        save_root=save_root,
        dataset_root=dataset_root,
        dataset_eval_root=dataset_eval_root,
        recon_model_root=recon_model_root,
        detect_model_root=detect_model_root,
        recog_model_root=recog_model_root,
        roc_root=roc_root,
        train_bg_filenames=str(filenames_root / "mirflickr25k_train.txt"),
        val_bg_filenames=str(filenames_root / "mirflickr25k_val.txt"),
        train_image_filenames=str(salman_lists / "train_image_WF_wFace_allSize.txt"),
        val_image_filenames=str(salman_lists / "val_image_WF_wFace_allSize.txt"),
        train_annot_filenames=str(salman_lists / "train_annot_WF_wFace_allSize.txt"),
        val_annot_filenames=str(salman_lists / "val_annot_WF_wFace_allSize.txt"),
    )
