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
        "alpha_pos": 1.0,
        "alpha_neg": 1.0,
        "label_smoothing": 0.0,
    },
    "sampler": "BalancedSampler",
    "lr_schedule": {
        "name": "WarmupCosine",
        "warmup_epochs": 3,
        "min_lr": 1e-6,
    },
    "mixup": False,
    "grad_clip_norm": 1.0,
    "preprocessing": "shared_4_channel_cache",
    "input_resolution": "same_preprocessed_tensor_shape",
    "augmentations": {
        "flip_prob": 0.5,
        "flip_spatial_axis": [0, 1, 2],
        "rot90_prob": 0.3,
        "affine_prob": 0.3,
        "affine_scale_range": 0.1,
        "intensity_shift_prob": 0.3,
        "intensity_shift_offset": 0.05,
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _candidate_paths(start_file: Path | None = None):
    env_path = os.environ.get("TRAINING_PROFILE_PATH")
    if env_path:
        yield Path(env_path)

    fname = "shared_training_profile.json"
    if start_file is None:
        start_dir = Path.cwd()
    else:
        start_dir = start_file.resolve().parent

    # current dir and all parents
    for p in [start_dir, *start_dir.parents]:
        yield p / fname


def load_training_profile(start_file: str | Path | None = None) -> Dict[str, Any]:
    sf = Path(start_file) if start_file is not None else None
    selected = None
    for cand in _candidate_paths(sf):
        if cand.exists():
            selected = cand
            break

    if selected is None:
        profile = dict(DEFAULT_PROFILE)
        profile["_profile_path"] = "<defaults>"
        return profile

    with open(selected, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    profile = _deep_merge(DEFAULT_PROFILE, loaded)
    profile["_profile_path"] = str(selected)
    return profile


def apply_profile_to_cfg(cfg: Any, profile: Dict[str, Any]) -> Any:
    """Map shared profile values to commonly used cfg attributes in-place."""
    early = profile.get("early_stopping", {})
    loss = profile.get("loss", {})
    sched = profile.get("lr_schedule", {})

    cfg.N_FOLDS = profile.get("folds", getattr(cfg, "N_FOLDS", 5))
    cfg.outer_folds = profile.get("folds", getattr(cfg, "outer_folds", 5))

    cfg.SEED = profile.get("seed", getattr(cfg, "SEED", 42))
    cfg.seed = profile.get("seed", getattr(cfg, "seed", 42))

    # Keep architecture-specific batch size from config for full-volume 3D runs.
    # (ResNet50 full min-crop training requires batch_size=1 for memory safety.)
    cfg.BATCH_SIZE = getattr(cfg, "BATCH_SIZE", getattr(cfg, "batch_size", 1))
    cfg.batch_size = getattr(cfg, "batch_size", getattr(cfg, "BATCH_SIZE", 1))

    cfg.WEIGHT_DECAY = profile.get("weight_decay", getattr(cfg, "WEIGHT_DECAY", 1e-4))
    cfg.weight_decay = profile.get("weight_decay", getattr(cfg, "weight_decay", 1e-4))

    cfg.learning_rate = profile.get("learning_rate", getattr(cfg, "learning_rate", 1e-4))
    cfg.LEARNING_RATE = profile.get("learning_rate", getattr(cfg, "LEARNING_RATE", 1e-4))

    cfg.epochs = profile.get("max_epochs", getattr(cfg, "epochs", 100))
    cfg.EPOCHS = profile.get("max_epochs", getattr(cfg, "EPOCHS", 100))

    cfg.patience = early.get("patience", getattr(cfg, "patience", 20))
    cfg.PATIENCE = early.get("patience", getattr(cfg, "PATIENCE", 20))

    gamma = loss.get("focal_gamma", 2.0)
    cfg.FOCAL_GAMMA = gamma

    alpha_pos = loss.get("alpha_pos", None)
    alpha_neg = loss.get("alpha_neg", None)
    if alpha_pos is not None and alpha_neg is not None:
        try:
            alpha_pos = float(alpha_pos)
            alpha_neg = float(alpha_neg)
            alpha_sum = alpha_pos + alpha_neg
            if alpha_pos >= 0.0 and alpha_neg >= 0.0 and alpha_sum > 0.0:
                # BCE-style positive class prior in focal alpha_t formulation.
                cfg.FOCAL_ALPHA = alpha_pos / alpha_sum
            else:
                cfg.FOCAL_ALPHA = getattr(cfg, "FOCAL_ALPHA", None)
        except (TypeError, ValueError):
            cfg.FOCAL_ALPHA = getattr(cfg, "FOCAL_ALPHA", None)
    else:
        cfg.FOCAL_ALPHA = getattr(cfg, "FOCAL_ALPHA", None)

    cfg.ACCUM_STEPS = profile.get("gradient_accumulation", getattr(cfg, "ACCUM_STEPS", 4))
    cfg.WARMUP_EPOCHS = sched.get("warmup_epochs", getattr(cfg, "WARMUP_EPOCHS", 3))
    cfg.MIN_LR = sched.get("min_lr", getattr(cfg, "MIN_LR", 1e-6))
    cfg.USE_MIXUP = profile.get("mixup", getattr(cfg, "USE_MIXUP", False))
    cfg.GRAD_CLIP_NORM = profile.get("grad_clip_norm", getattr(cfg, "GRAD_CLIP_NORM", 1.0))

    return cfg
