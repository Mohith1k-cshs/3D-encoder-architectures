"""SimMIM 3D pretraining entry point for HPC GPU.

Runs masked image modeling on the existing preprocessed 4-channel cache:
  /common/doutlab/Vision3D_models/preprocessed/{ispy1,ispy2,duke}

No external pretrained weights are used.
"""

import os
import sys
import json
import copy
import importlib.util
from pathlib import Path
from datetime import datetime
import argparse

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

# Ensure Swin-Transformer modules are found first on HPC.
_SWIN_DIR = str(Path(__file__).resolve().parent)
if _SWIN_DIR in sys.path:
    sys.path.remove(_SWIN_DIR)
sys.path.insert(0, _SWIN_DIR)

# Keep repo root importable, but never ahead of Swin-Transformer modules.
_ROOT_LOCAL = str(Path(__file__).resolve().parents[1])
if _ROOT_LOCAL in sys.path:
    sys.path.remove(_ROOT_LOCAL)
sys.path.append(_ROOT_LOCAL)

from training_profile import load_training_profile, apply_profile_to_cfg


def _bind_local_dataset_module() -> None:
    """Force `dataset` import to resolve to Swin-Transformer/dataset.py."""
    dataset_path = Path(__file__).resolve().with_name("dataset.py")
    if not dataset_path.exists():
        raise FileNotFoundError(f"Expected dataset.py not found: {dataset_path}")

    spec = importlib.util.spec_from_file_location("dataset", str(dataset_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load dataset module spec from: {dataset_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["dataset"] = module


def _validate_cache_channels(cache_dir: Path, expected_channels: int = 4, n_samples: int = 3):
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
                f"IN_CHANNELS={expected_channels} does not match cache channels={got_channels} in {p}"
            )


def _patch_cfg_for_simmim(dataset: str):
    import config_hpc_swin as _cfg_module

    if dataset == "duke":
        cfg_obj = _cfg_module.HPCSwinDuke()
    elif dataset == "spy1":
        cfg_obj = _cfg_module.HPCSwinISPY1()
    elif dataset == "spy2":
        cfg_obj = _cfg_module.HPCSwinISPY2()
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    profile = load_training_profile(__file__)
    apply_profile_to_cfg(_cfg_module.CFG, profile)

    _cfg_module.CFG.DATASET = dataset
    _cfg_module.CFG.PREPROCESS_DIR = str(cfg_obj.preprocessed_dir)
    _cfg_module.CFG.OUTPUT_DIR = str(Path(cfg_obj.output_dir) / "simmim_pretrain")
    _cfg_module.CFG.IN_CHANNELS = 4

    _cfg_module.CFG.EMBED_DIM = int(getattr(_cfg_module.CFG, "EMBED_DIM", 48))
    _cfg_module.CFG.PATCH_SIZE = int(getattr(_cfg_module.CFG, "PATCH_SIZE", 2))
    _cfg_module.CFG.DEPTHS = tuple(getattr(_cfg_module.CFG, "DEPTHS", (2, 2, 2, 2)))
    _cfg_module.CFG.NUM_HEADS = tuple(getattr(_cfg_module.CFG, "NUM_HEADS", (3, 6, 12, 24)))
    _cfg_module.CFG.WINDOW_SIZE = tuple(getattr(_cfg_module.CFG, "WINDOW_SIZE", (7, 7, 7)))
    if dataset == "spy1":
        _cfg_module.CFG.WINDOW_SIZE = (3, 3, 3)

    _cfg_module.CFG.USE_CHECKPOINT = True

    _cfg_module.CFG.BATCH_SIZE = 1
    _cfg_module.CFG.WEIGHT_DECAY = float(getattr(_cfg_module.CFG, "WEIGHT_DECAY", 1e-4))
    _cfg_module.CFG.LEARNING_RATE = float(getattr(_cfg_module.CFG, "LEARNING_RATE", 1e-4))
    _cfg_module.CFG.EPOCHS = int(getattr(_cfg_module.CFG, "EPOCHS", 100))
    _cfg_module.CFG.ACCUM_STEPS = int(getattr(_cfg_module.CFG, "ACCUM_STEPS", 4))
    _cfg_module.CFG.WARMUP_EPOCHS = int(getattr(_cfg_module.CFG, "WARMUP_EPOCHS", 3))
    _cfg_module.CFG.MIN_LR = float(getattr(_cfg_module.CFG, "MIN_LR", 1e-6))
    _cfg_module.CFG.GRAD_CLIP_NORM = float(getattr(_cfg_module.CFG, "GRAD_CLIP_NORM", 1.0))

    _cfg_module.CFG.SIMMIM_MASK_RATIO = float(getattr(_cfg_module.CFG, "SIMMIM_MASK_RATIO", 0.6))
    _cfg_module.CFG.UNIFIED_PROFILE_PATH = profile.get("_profile_path", "<defaults>")

    aug = profile.get("augmentations", {})
    _cfg_module.CFG.AUG = {
        "flip_prob": float(aug.get("flip_prob", 0.5)),
        "rot90_prob": float(aug.get("rot90_prob", 0.3)),
        "affine_prob": float(aug.get("affine_prob", 0.3)),
        "affine_scale_range": float(aug.get("affine_scale_range", 0.1)),
        "intensity_shift_prob": float(aug.get("intensity_shift_prob", 0.3)),
        "intensity_shift_offset": float(aug.get("intensity_shift_offset", 0.05)),
    }

    sys.modules["config"] = _cfg_module
    _bind_local_dataset_module()
    return cfg_obj, _cfg_module.CFG


def _save_checkpoint(path: Path, epoch: int, model: nn.Module, optimizer, scheduler, best_loss: float):
    payload = {
        "epoch": int(epoch),
        "best_loss": float(best_loss),
        "model_state_dict": model.state_dict(),
        "encoder_state_dict": model.encoder_state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "timestamp": datetime.now().isoformat(),
    }
    torch.save(payload, path)


def run_dataset(dataset: str):
    cfg_obj, cfg = _patch_cfg_for_simmim(dataset)
    print(f"Resolved config module: {getattr(sys.modules.get('config'), '__file__', '<runtime>')}")
    print(f"Resolved dataset module: {getattr(sys.modules.get('dataset'), '__file__', '<runtime>')}")

    cache = Path(cfg.PREPROCESS_DIR)
    if not cache.exists():
        raise FileNotFoundError(f"Cache dir not found: {cache}")
    _validate_cache_channels(cache, expected_channels=int(getattr(cfg, "IN_CHANNELS", 4)))

    out_dir = Path(cfg.OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Dataset: {dataset}")
    print(f"Cache: {cache}")
    print(f"Output: {out_dir}")
    print(f"Unified training profile: {getattr(cfg, 'UNIFIED_PROFILE_PATH', '<unknown>')}")

    from dataset_simmim import build_simmim_loader
    from simmim_3d import SimMIM3D

    loader, pt_paths = build_simmim_loader(
        preprocessed_dir=cache,
        batch_size=int(getattr(cfg, "BATCH_SIZE", 1)),
        num_workers=int(getattr(cfg_obj, "num_workers", 0)),
    )
    print(f"Pretraining samples: {len(pt_paths)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = SimMIM3D(
        in_channels=int(getattr(cfg, "IN_CHANNELS", 4)),
        embed_dim=int(getattr(cfg, "EMBED_DIM", 48)),
        patch_size=int(getattr(cfg, "PATCH_SIZE", 2)),
        depths=tuple(getattr(cfg, "DEPTHS", (2, 2, 2, 2))),
        num_heads=tuple(getattr(cfg, "NUM_HEADS", (3, 6, 12, 24))),
        window_size=tuple(getattr(cfg, "WINDOW_SIZE", (7, 7, 7))),
        drop_rate=float(getattr(cfg, "DROP_RATE", 0.1)),
        attn_drop_rate=float(getattr(cfg, "ATTN_DROP_RATE", 0.1)),
        drop_path_rate=float(getattr(cfg, "DROP_PATH_RATE", 0.2)),
        use_checkpoint=bool(getattr(cfg, "USE_CHECKPOINT", True)),
        mask_ratio=float(getattr(cfg, "SIMMIM_MASK_RATIO", 0.6)),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(getattr(cfg, "LEARNING_RATE", 1e-4)),
        weight_decay=float(getattr(cfg, "WEIGHT_DECAY", 1e-4)),
    )
    n_epochs = int(getattr(cfg, "EPOCHS", 100))
    warmup_epochs = int(getattr(cfg, "WARMUP_EPOCHS", 3))
    min_lr = float(getattr(cfg, "MIN_LR", 1e-6))
    scheduler = SequentialLR(
        optimizer,
        [
            LinearLR(optimizer, start_factor=0.01, total_iters=max(1, warmup_epochs)),
            CosineAnnealingLR(optimizer, T_max=max(n_epochs - warmup_epochs, 1), eta_min=min_lr),
        ],
        milestones=[max(1, warmup_epochs)],
    )

    scaler = GradScaler("cuda") if device.type == "cuda" else None
    accum_steps = max(1, int(getattr(cfg, "ACCUM_STEPS", 4)))
    grad_clip = float(getattr(cfg, "GRAD_CLIP_NORM", 1.0))

    best_loss = float("inf")
    best_state = None

    for ep in range(1, n_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running = 0.0
        seen = 0

        for step, batch in enumerate(loader):
            img = batch["image"].to(device, non_blocking=True)

            with autocast(device_type="cuda", enabled=(scaler is not None)):
                loss, _, _ = model(img)
                loss = loss / accum_steps

            if scaler is not None:
                scaler.scale(loss).backward()
                if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            else:
                loss.backward()
                if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

            running += loss.item() * accum_steps * img.size(0)
            seen += img.size(0)

        scheduler.step()
        epoch_loss = running / max(1, seen)

        if epoch_loss < best_loss:
            best_loss = float(epoch_loss)
            best_state = copy.deepcopy(model.state_dict())

        lr = optimizer.param_groups[0]["lr"]
        print(f"Epoch {ep:3d}/{n_epochs}  simmim_loss={epoch_loss:.6e}  lr={lr:.6e}")

        if ep % 5 == 0 or ep == n_epochs:
            _save_checkpoint(
                out_dir / "simmim_last.pt",
                ep,
                model,
                optimizer,
                scheduler,
                best_loss,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    _save_checkpoint(
        out_dir / "simmim_best.pt",
        n_epochs,
        model,
        optimizer,
        scheduler,
        best_loss,
    )

    summary = {
        "timestamp": datetime.now().isoformat(),
        "dataset": dataset,
        "n_samples": len(pt_paths),
        "epochs": n_epochs,
        "batch_size": int(getattr(cfg, "BATCH_SIZE", 1)),
        "accum_steps": accum_steps,
        "learning_rate": float(getattr(cfg, "LEARNING_RATE", 1e-4)),
        "weight_decay": float(getattr(cfg, "WEIGHT_DECAY", 1e-4)),
        "mask_ratio": float(getattr(cfg, "SIMMIM_MASK_RATIO", 0.6)),
        "best_loss": float(best_loss),
        "checkpoint_best": str(out_dir / "simmim_best.pt"),
        "checkpoint_last": str(out_dir / "simmim_last.pt"),
    }
    with open(out_dir / "simmim_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary: {out_dir / 'simmim_results.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SimMIM 3D pretraining on HPC")
    parser.add_argument("--dataset", choices=["spy1", "spy2", "duke"], default="spy1")
    args = parser.parse_args()
    run_dataset(args.dataset)
