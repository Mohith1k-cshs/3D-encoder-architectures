"""
CvT3D GPU training entry point for HPC.

Uses shared preprocessed cache:
  /common/doutlab/Vision3D_models/preprocessed/{ispy1,ispy2,duke}

Usage:
    python train_hpc_cvt3d.py --dataset spy1
    python train_hpc_cvt3d.py --dataset spy2
    python train_hpc_cvt3d.py --dataset duke
"""

import os
import sys
from pathlib import Path
import argparse
import torch

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

# Ensure project modules resolve first on HPC
sys.path.insert(0, "/common/doutlab/Vision3D_models/Swin-Transformer")
_ROOT_LOCAL = Path(__file__).resolve().parents[1]
if str(_ROOT_LOCAL) not in sys.path:
    sys.path.insert(0, str(_ROOT_LOCAL))

from training_profile import load_training_profile, apply_profile_to_cfg


def _validate_cache_channels(cache_dir: Path, expected_channels: int, n_samples: int = 3):
    pt_files = sorted(cache_dir.glob("*.pt"))
    if not pt_files:
        raise RuntimeError(f"No .pt files found in cache dir: {cache_dir}")

    to_check = pt_files[: max(1, min(n_samples, len(pt_files)))]
    for p in to_check:
        payload = torch.load(p, map_location="cpu", weights_only=False)
        img = payload.get("image") if isinstance(payload, dict) else payload
        if not torch.is_tensor(img):
            raise TypeError(f"Unsupported cache payload type in {p}: {type(payload)}")
        if img.ndim != 4:
            raise ValueError(f"Expected 4D tensor (C,D,H,W) in {p}, got shape {tuple(img.shape)}")
        got_channels = int(img.shape[0])
        if got_channels != int(expected_channels):
            raise ValueError(
                f"CFG.IN_CHANNELS={expected_channels} does not match cache tensor channels={got_channels} in {p}"
            )


def _patch_config_for_cvt(dataset: str):
    import config_hpc_swin as _cfg_module

    profile = load_training_profile(__file__)

    if dataset == "duke":
        cfg_obj = _cfg_module.HPCSwinDuke()
    elif dataset == "spy1":
        cfg_obj = _cfg_module.HPCSwinISPY1()
    elif dataset == "spy2":
        cfg_obj = _cfg_module.HPCSwinISPY2()
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    # Core shared paths/metadata
    _cfg_module.CFG.DATASET = dataset
    _cfg_module.CFG.PREPROCESS_DIR = str(cfg_obj.preprocessed_dir)
    if dataset == "duke" and hasattr(cfg_obj, "duke_metadata_csv"):
        _cfg_module.CFG.METADATA_CSV = str(cfg_obj.duke_metadata_csv)
    else:
        _cfg_module.CFG.METADATA_CSV = str(cfg_obj.metadata_csv)

    # Output segregation for CvT
    root = Path("/common/doutlab/Vision3D_models/Swin-Transformer")
    _cfg_module.CFG.OUTPUT_DIR = str(root / f"outputs_hpc_gpu_cvt3d_{dataset}")

    # Training controls
    _cfg_module.CFG.N_FOLDS = cfg_obj.outer_folds
    _cfg_module.CFG.SEED = 42
    apply_profile_to_cfg(_cfg_module.CFG, profile)
    # CvT attention is memory-heavy with variable full-volume tensors; keep per-step batch at 1.
    _cfg_module.CFG.BATCH_SIZE = 1
    _cfg_module.CFG.WEIGHT_DECAY = float(getattr(_cfg_module.CFG, "WEIGHT_DECAY", 1e-4))
    _cfg_module.CFG.PATIENCE = int(getattr(_cfg_module.CFG, "PATIENCE", 20))
    _cfg_module.CFG.FOCAL_GAMMA = float(getattr(_cfg_module.CFG, "FOCAL_GAMMA", cfg_obj.FOCAL_GAMMA))
    _cfg_module.CFG.CVT_EPOCHS = int(getattr(_cfg_module.CFG, "EPOCHS", 100))
    _cfg_module.CFG.CVT_LR = float(getattr(_cfg_module.CFG, "LEARNING_RATE", 1e-4))
    _cfg_module.CFG.ACCUM_STEPS = int(getattr(_cfg_module.CFG, "ACCUM_STEPS", 4))
    _cfg_module.CFG.WARMUP_EPOCHS = int(getattr(_cfg_module.CFG, "WARMUP_EPOCHS", 3))
    _cfg_module.CFG.MIN_LR = float(getattr(_cfg_module.CFG, "MIN_LR", 1e-6))
    _cfg_module.CFG.UNIFIED_PROFILE_PATH = profile.get("_profile_path", "<defaults>")

    # CvT-specific hyperparams
    _cfg_module.CFG.IN_CHANNELS = 4
    # Enable full min-crop volume training (audit fix: was False, discarded 85% of data)
    _cfg_module.CFG.CVT_USE_FULL_VOLUME = True
    _cfg_module.CFG.CVT_DIMS = (64, 128, 256)
    _cfg_module.CFG.CVT_DEPTHS = (1, 2, 8)
    _cfg_module.CFG.CVT_NUM_HEADS = (1, 4, 8)
    _cfg_module.CFG.CVT_MLP_RATIO = 4.0
    _cfg_module.CFG.CVT_DROP_PATH_RATE = 0.1
    _cfg_module.CFG.CVT_DROPOUT = 0.3
    _cfg_module.CFG.CVT_EPOCHS = int(getattr(_cfg_module.CFG, "CVT_EPOCHS", 100))
    _cfg_module.CFG.CVT_LR = float(getattr(_cfg_module.CFG, "CVT_LR", 1e-4))

    # Augmentation defaults consumed by dataset_cvt3d.py
    aug = profile.get("augmentations", {})
    scale = float(aug.get("affine_scale_range", 0.1))
    shift = float(aug.get("intensity_shift_offset", 0.05))
    _cfg_module.CFG.AUG = {
        "flip_prob": float(aug.get("flip_prob", 0.5)),
        "rot90_prob": float(aug.get("rot90_prob", 0.3)),
        "scale_range": (1.0 - scale, 1.0 + scale),
        "shift_range": (-shift, shift),
        "noise_std": 0.0,
        "noise_prob": 0.0,
        "cutout_prob": 0.0,
        "cutout_size": (1, 1, 1),
    }

    # Ensure downstream imports use this patched CFG
    sys.modules["config"] = _cfg_module
    return cfg_obj


def run_dataset(dataset: str):
    cfg = _patch_config_for_cvt(dataset)

    cache = cfg.preprocessed_dir
    if not cache.exists():
        print(f"ERROR: cache dir not found: {cache}")
        sys.exit(1)

    n = sum(1 for _ in cache.glob("*.pt"))
    if n == 0:
        print(f"ERROR: no .pt files in {cache}")
        sys.exit(1)

    print(f"  Cache: {n} .pt files in {cache}")
    _validate_cache_channels(cache, int(getattr(sys.modules["config"].CFG, "IN_CHANNELS", 4)))
    print(f"  Cache channel check passed: IN_CHANNELS={sys.modules['config'].CFG.IN_CHANNELS}")
    print(f"  Unified training profile: {getattr(sys.modules['config'].CFG, 'UNIFIED_PROFILE_PATH', '<unknown>')}")
    print(f"  Output: {sys.modules['config'].CFG.OUTPUT_DIR}")

    ds_label = {"spy1": "ISPY-1", "spy2": "ISPY-2", "duke": "Duke"}[dataset]
    print(f"\n=== Training CvT3D on {ds_label} (HPC GPU) ===")

    try:
        import train_cvt3d
    except ModuleNotFoundError:
        import importlib.util
        p = Path(__file__).resolve().with_name("train_cvt3d.py")
        if not p.exists():
            raise ModuleNotFoundError(f"train_cvt3d.py not found at expected path: {p}")
        spec = importlib.util.spec_from_file_location("train_cvt3d", str(p))
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load spec for {p}")
        train_cvt3d = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(train_cvt3d)

    train_cvt3d.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CvT3D HPC GPU training")
    parser.add_argument("--dataset", choices=["spy1", "spy2", "duke"], default="spy1")
    args = parser.parse_args()
    run_dataset(args.dataset)
