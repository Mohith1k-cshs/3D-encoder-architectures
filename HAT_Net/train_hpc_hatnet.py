"""
HAT_Net GPU training entry point for HPC.

Trains on preprocessed .pt tensors cached at /common/doutlab/Vision3D_models/
using unified single-phase training in train_v2.py (no phased training).

Usage:
    python train_hpc_hatnet.py --dataset spy1
    python train_hpc_hatnet.py --dataset spy2
    python train_hpc_hatnet.py --dataset duke

Submit via SLURM:
    sbatch run_hpc_gpu_hatnet.slurm
"""
import os, sys
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
from pathlib import Path
import torch

# Ensure HAT_Net modules are found first
sys.path.insert(0, "/common/doutlab/Vision3D_models/HAT_Net")
_ROOT_LOCAL = Path(__file__).resolve().parents[1]
if str(_ROOT_LOCAL) not in sys.path:
    sys.path.insert(0, str(_ROOT_LOCAL))

import argparse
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


def _patch_config_and_dataset(dataset):
    """Patch config + model modules for HPC, configuring CFG for train_v2."""
    import config_hpc_hatnet as _cfg_module

    if dataset == "duke":
        cfg_obj = _cfg_module.HPCHATNetDuke()
    elif dataset == "spy1":
        cfg_obj = _cfg_module.HPCHATNetISPY1()
    elif dataset == "spy2":
        cfg_obj = _cfg_module.HPCHATNetISPY2()
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    profile = load_training_profile(__file__)

    # Sync CFG attributes for train_v2.py (expects Uppercase attributes)
    _cfg_module.CFG.OUTPUT_DIR       = str(cfg_obj.output_dir)
    _cfg_module.CFG.PREPROCESS_DIR   = str(cfg_obj.preprocessed_dir)
    if dataset == "duke" and hasattr(cfg_obj, "duke_metadata_csv"):
        _cfg_module.CFG.METADATA_CSV = str(cfg_obj.duke_metadata_csv)
    else:
        _cfg_module.CFG.METADATA_CSV = str(cfg_obj.metadata_csv)
    _cfg_module.CFG.N_FOLDS          = cfg_obj.outer_folds
    _cfg_module.CFG.SEED             = 42
    _cfg_module.CFG.IN_CHANNELS      = 4
    # HAT_Net Tiny 3D hyperparameters
    _cfg_module.CFG.MODEL_NAME       = "hatnet_tiny_3d"
    _cfg_module.CFG.HAT_DIMS         = (48, 96, 240, 384)
    _cfg_module.CFG.HAT_HEAD_DIM     = 48
    _cfg_module.CFG.HAT_EXPANSIONS   = (8, 8, 4, 4)
    _cfg_module.CFG.HAT_GRID_SIZES   = (2, 2, 2, 1)
    _cfg_module.CFG.HAT_DS_RATIOS    = (2, 2, 2, 1)
    _cfg_module.CFG.HAT_DEPTHS       = (2, 2, 6, 3)
    _cfg_module.CFG.HAT_KERNEL_SIZES = (3, 3, 3, 3)
    _cfg_module.CFG.DROP_RATE        = 0.1
    _cfg_module.CFG.ATTN_DROP_RATE    = 0.1
    _cfg_module.CFG.DROP_PATH_RATE   = 0.2
    _cfg_module.CFG.USE_PRETRAINED   = False          # train from scratch
    apply_profile_to_cfg(_cfg_module.CFG, profile)
    # Variable-size full-volume tensors are memory heavy for HAT_Net; keep per-step batch at 1.
    _cfg_module.CFG.BATCH_SIZE       = 1
    _cfg_module.CFG.WEIGHT_DECAY     = float(getattr(_cfg_module.CFG, "WEIGHT_DECAY", 1e-4))
    _cfg_module.CFG.LEARNING_RATE    = float(getattr(_cfg_module.CFG, "LEARNING_RATE", 1e-4))
    _cfg_module.CFG.EPOCHS           = int(getattr(_cfg_module.CFG, "EPOCHS", 100))
    _cfg_module.CFG.PATIENCE         = int(getattr(_cfg_module.CFG, "PATIENCE", 20))
    _cfg_module.CFG.ACCUM_STEPS      = int(getattr(_cfg_module.CFG, "ACCUM_STEPS", 4))
    _cfg_module.CFG.WARMUP_EPOCHS    = int(getattr(_cfg_module.CFG, "WARMUP_EPOCHS", 3))
    _cfg_module.CFG.MIN_LR           = float(getattr(_cfg_module.CFG, "MIN_LR", 1e-6))
    _cfg_module.CFG.USE_MIXUP        = bool(getattr(_cfg_module.CFG, "USE_MIXUP", False))
    _cfg_module.CFG.FOCAL_GAMMA      = float(getattr(_cfg_module.CFG, "FOCAL_GAMMA", cfg_obj.FOCAL_GAMMA))

    # Requirement: use full preprocessed volume, no crop.
    _cfg_module.CFG.HAT_USE_FULL_VOLUME = True

    aug = profile.get("augmentations", {})
    _cfg_module.CFG.AUG = {
        "flip_prob": float(aug.get("flip_prob", 0.5)),
        "rot90_prob": float(aug.get("rot90_prob", 0.3)),
        "affine_prob": float(aug.get("affine_prob", 0.3)),
        "affine_scale_range": float(aug.get("affine_scale_range", 0.1)),
        "intensity_shift_prob": float(aug.get("intensity_shift_prob", 0.3)),
        "intensity_shift_offset": float(aug.get("intensity_shift_offset", 0.05)),
    }

    _cfg_module.CFG.UNIFIED_PROFILE_PATH = profile.get("_profile_path", "<defaults>")

    # Critical ordering: patch config BEFORE importing model.
    # model.py does `from config import CFG` at import time.
    sys.modules["config"] = _cfg_module

    # train_v2 imports `model`, so patch it after config is in sys.modules.
    import model as _hat_model
    sys.modules["model"] = _hat_model

    return cfg_obj


def run_dataset(dataset):
    cfg = _patch_config_and_dataset(dataset)

    # Verify cache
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

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    # Force fresh run: remove stale resume checkpoint if present.
    ckpt = cfg.output_dir / "training_v2_checkpoint.pt"
    if ckpt.exists():
        try:
            ckpt.unlink()
            print(f"  Removed stale checkpoint: {ckpt}")
        except Exception as e:
            print(f"  WARN: failed to remove stale checkpoint {ckpt}: {e}")
    print(f"  Output: {cfg.output_dir}")

    ds_label = {"spy1": "ISPY-1", "spy2": "ISPY-2", "duke": "Duke"}[dataset]
    print(f"\n=== Training HAT_Net Tiny 3D on {ds_label} (HPC GPU, no pretrained) ===")

    # train_v2.main() is unified single-phase training entry point
    try:
        import train_v2
    except ModuleNotFoundError:
        # Defensive fallback: load train_v2 directly from file path.
        import importlib.util
        train_v2_path = Path(__file__).resolve().with_name("train_v2.py")
        if not train_v2_path.exists():
            raise ModuleNotFoundError(
                f"train_v2.py not found at expected path: {train_v2_path}"
            )
        spec = importlib.util.spec_from_file_location("train_v2", str(train_v2_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load spec for {train_v2_path}")
        train_v2 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(train_v2)

    train_v2.main()


RUNNERS = {
    "spy1": lambda: run_dataset("spy1"),
    "spy2": lambda: run_dataset("spy2"),
    "duke": lambda: run_dataset("duke"),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HAT_Net HPC GPU training")
    parser.add_argument("--dataset", choices=["spy1", "spy2", "duke"], default="spy1")
    args = parser.parse_args()
    RUNNERS[args.dataset]()
