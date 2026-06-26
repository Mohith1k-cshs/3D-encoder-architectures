"""Shared unified training profile loader used across all architectures."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict


DEFAULT_PROFILE: Dict[str, Any] = {
    "folds": 5,
    "cv_seed": 42,
    "seed": 42,
    "optimizer": "AdamW",
    "learning_rate": 1e-4,
    "weight_decay": 1e-4,
    "batch_size": 8,
    "gradient_accumulation": 4,
    "effective_batch_size": 32,
    "max_epochs": 100,
    "early_stopping": {
        "patience": 20,
        "monitor": "val_auc",
        "mode": "max",
        "restore_best_weights": True,
    },
    "loss": {
        "name": "FocalLoss",
        "focal_gamma": 2.0,
        "focal_alpha": None,
    },
    "scheduler": {
        "name": "cosine",
        "warmup_epochs": 3,
        "min_lr": 1e-6,
    },
    "augmentations": {
        "flip_prob": 0.5,
        "rot90_prob": 0.3,
        "intensity_shift_prob": 0.3,
        "intensity_shift_offset": 0.05,
    },
    "mixup": False,
    "mixup_alpha": 0.4,
    "label_smoothing": 0.0,
    "dropout": 0.0,
    "drop_path": 0.0,
    "grad_clip_norm": 1.0,
}


def load_training_profile(caller_file: str = __file__) -> Dict[str, Any]:
    """Load training profile, checking shared location first, then local fallback."""
    caller = Path(caller_file).resolve().parent

    search_paths = [
        Path("/common/doutlab/Vision3D_models/shared_training_profile.json"),
        Path("/common/doutlab/Vision3D_models/training_profile.json"),
        caller / "shared_training_profile.json",
        caller / "training_profile.json",
        Path(__file__).parent.parent / "shared_training_profile.json",
    ]

    for path in search_paths:
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as f:
                    profile = json.load(f)
                profile["_profile_path"] = str(path)
                return profile
            except Exception:
                pass

    profile = DEFAULT_PROFILE.copy()
    profile["_profile_path"] = "<defaults>"
    return profile


def apply_profile_to_cfg(cfg: Any, profile: Dict[str, Any]) -> None:
    """Apply profile values to a config object (dataclass or SimpleNamespace)."""
    mapping = {
        "folds": "N_FOLDS",
        "cv_seed": "SEED",
        "seed": "SEED",
        "learning_rate": "LEARNING_RATE",
        "weight_decay": "WEIGHT_DECAY",
        "batch_size": "BATCH_SIZE",
        "gradient_accumulation": "ACCUM_STEPS",
        "max_epochs": "EPOCHS",
        "focal_gamma": "FOCAL_GAMMA",
        "focal_alpha": "FOCAL_ALPHA",
        "warmup_epochs": "WARMUP_EPOCHS",
        "min_lr": "MIN_LR",
        "mixup": "USE_MIXUP",
        "grad_clip_norm": "GRAD_CLIP_NORM",
    }

    for profile_key, cfg_key in mapping.items():
        if hasattr(cfg, cfg_key) and profile_key in profile:
            val = profile[profile_key]
            if isinstance(val, dict):
                continue
            setattr(cfg, cfg_key, val)

    if "early_stopping" in profile:
        es = profile["early_stopping"]
        if isinstance(es, dict):
            if hasattr(cfg, "PATIENCE") and "patience" in es:
                setattr(cfg, "PATIENCE", int(es["patience"]))


def merge_profile_defaults(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Merge DEFAULT_PROFILE over profile so missing keys get safe defaults."""
    result = DEFAULT_PROFILE.copy()
    for k, v in profile.items():
        if isinstance(v, dict) and k in DEFAULT_PROFILE and isinstance(DEFAULT_PROFILE[k], dict):
            result[k] = {**DEFAULT_PROFILE[k], **v}
        else:
            result[k] = v
    return result