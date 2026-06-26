"""HPC 3D MambaVision-L2 training (5-fold CV, fair comparison protocol).

Trains from scratch on preprocessed 4-channel tensors:
  Ch0=pre, Ch1=early, Ch2=late, Ch3=binary tumor mask

Datasets run separately:
  --dataset spy1 | spy2 | duke
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset, Sampler

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from training_profile import apply_profile_to_cfg, load_training_profile

try:
    from mamba_vision import mamba_vision_T_3d
except Exception:
    from .mamba_vision import mamba_vision_T_3d


HPC_ROOT = Path("/common/doutlab/Vision3D_models")


@dataclass
class HPCConfig:
    DATASET: str
    PREPROCESS_DIR: str
    METADATA_CSV: str
    OUTPUT_DIR: str
    N_FOLDS: int = 5
    SEED: int = 42
    IN_CHANNELS: int = 4
    BATCH_SIZE: int = 1
    NUM_WORKERS: int = 2
    LEARNING_RATE: float = 1e-4
    WEIGHT_DECAY: float = 1e-4
    EPOCHS: int = 100
    PATIENCE: int = 20
    ACCUM_STEPS: int = 4
    WARMUP_EPOCHS: int = 3
    MIN_LR: float = 1e-6
    FOCAL_GAMMA: float = 2.0
    FOCAL_ALPHA: float | None = None
    USE_MIXUP: bool = False
    GRAD_CLIP_NORM: float = 1.0
    USE_PRETRAINED: bool = False


def _dataset_cfg(dataset: str) -> HPCConfig:
    if dataset == "spy1":
        return HPCConfig(
            DATASET="spy1",
            PREPROCESS_DIR=str(HPC_ROOT / "preprocessed" / "ispy1"),
            METADATA_CSV=str(HPC_ROOT / "BreastDCEDL-main" / "BreastDCEDL_metadata_min_crop.csv"),
            OUTPUT_DIR=str(HPC_ROOT / "MambaVision" / "outputs_hpc_gpu_ispy1"),
            NUM_WORKERS=2,
        )
    if dataset == "spy2":
        return HPCConfig(
            DATASET="spy2",
            PREPROCESS_DIR=str(HPC_ROOT / "preprocessed" / "ispy2"),
            METADATA_CSV=str(HPC_ROOT / "BreastDCEDL-main" / "BreastDCEDL_metadata_min_crop.csv"),
            OUTPUT_DIR=str(HPC_ROOT / "MambaVision" / "outputs_hpc_gpu_ispy2"),
            NUM_WORKERS=2,
        )
    if dataset == "duke":
        return HPCConfig(
            DATASET="duke",
            PREPROCESS_DIR=str(HPC_ROOT / "preprocessed" / "duke"),
            METADATA_CSV=str(HPC_ROOT / "BreastDCEDL-main" / "BreastDCEDL_metadata_min_crop.csv"),
            OUTPUT_DIR=str(HPC_ROOT / "MambaVision" / "outputs_hpc_gpu_duke"),
            NUM_WORKERS=2,
        )
    raise ValueError(f"Unknown dataset: {dataset}")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def _check_cuda():
    print(f"Torch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA is not available. This run must use an HPC GPU node.")
    print(f"GPU: {torch.cuda.get_device_name(0)}")


def _load_pt_image(path: str, expected_channels: int = 4) -> torch.Tensor:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        img = payload.get("image", None)
        if img is None:
            raise ValueError(f"Dict cache missing 'image': {path}")
    elif torch.is_tensor(payload):
        img = payload
    else:
        raise TypeError(f"Unsupported .pt payload type in {path}: {type(payload)}")

    img = img.float()
    if img.ndim != 4:
        raise ValueError(f"Expected (C,D,H,W) in {path}, got {tuple(img.shape)}")
    if int(img.shape[0]) != int(expected_channels):
        raise ValueError(
            f"Expected {expected_channels} channels in {path}, got {int(img.shape[0])}"
        )
    img[3] = (img[3] > 0.5).float()
    return img


# ── Tumor-centered crop (Sonnet change for memory-safe fixed-size input) ──

CROP_INPUT_SIZE = (64, 64, 64)
CROP_TUMOR_MARGIN = 10


def _bbox_from_mask(mask: torch.Tensor, margin: int = 10):
    """Return (dmin, dmax, hmin, hmax, wmin, wmax) from binary mask or None."""
    nz = torch.nonzero(mask > 0.5, as_tuple=False)
    if nz.numel() == 0:
        return None
    d, h, w = mask.shape
    dmin = max(0, int(nz[:, 0].min()) - margin)
    dmax = min(d - 1, int(nz[:, 0].max()) + margin)
    hmin = max(0, int(nz[:, 1].min()) - margin)
    hmax = min(h - 1, int(nz[:, 1].max()) + margin)
    wmin = max(0, int(nz[:, 2].min()) - margin)
    wmax = min(w - 1, int(nz[:, 2].max()) + margin)
    return dmin, dmax, hmin, hmax, wmin, wmax


def _crop_resize_to_target(img: torch.Tensor, target_size=(64, 64, 64), margin: int = 10):
    """Tumor-centered crop + resize for memory-safe fixed-size input.

    img: (C, D, H, W) with Ch3 = binary tumor/FTV mask.
    """
    tumor_mask = img[3]
    bbox = _bbox_from_mask(tumor_mask, margin=margin)

    if bbox is None:
        # No tumor mask found — resize full volume
        img_out = F.interpolate(
            img.unsqueeze(0), size=target_size, mode="trilinear", align_corners=False
        ).squeeze(0)
        return img_out

    dmin, dmax, hmin, hmax, wmin, wmax = bbox
    img_crop = img[:, dmin:dmax + 1, hmin:hmax + 1, wmin:wmax + 1]
    img_out = F.interpolate(
        img_crop.unsqueeze(0), size=target_size, mode="trilinear", align_corners=False
    ).squeeze(0)
    return img_out


def _check_cache_channels(cache_dir: Path, expected_channels: int, n_samples: int = 3):
    pt_files = sorted(cache_dir.glob("*.pt"))
    if not pt_files:
        raise RuntimeError(f"No .pt files found in cache dir: {cache_dir}")
    for p in pt_files[: max(1, min(n_samples, len(pt_files)))]:
        _ = _load_pt_image(str(p), expected_channels=expected_channels)


def _build_labels_from_metadata(cfg: HPCConfig, all_files: List[str]):
    meta = pd.read_csv(cfg.METADATA_CSV)
    if "pid" not in meta.columns or "pCR" not in meta.columns:
        raise ValueError(f"Metadata must contain pid and pCR columns: {cfg.METADATA_CSV}")

    meta = meta[["pid", "pCR"]].copy()
    meta["pid"] = meta["pid"].astype(str)
    meta = meta.dropna(subset=["pCR"])
    meta["pCR"] = meta["pCR"].astype(float).round().astype(int)
    label_map = dict(zip(meta["pid"], meta["pCR"]))

    labels, pids = [], []
    for f in all_files:
        pid = Path(f).stem
        if pid in label_map:
            labels.append(int(label_map[pid]))
            pids.append(pid)

    if len(pids) == 0:
        raise ValueError("No labeled patients matched PREPROCESS_DIR and METADATA_CSV")

    return np.array(labels), np.array(pids), label_map


class PCRTensorDataset(Dataset):
    def __init__(self, pt_paths: List[str], labels_by_pid: Dict[str, int], train: bool, aug_cfg: Dict):
        self.paths = list(pt_paths)
        self.labels_by_pid = labels_by_pid
        self.train = train
        self.aug_cfg = aug_cfg or {}

        self.pids = [Path(p).stem for p in self.paths]
        self.labels = np.array([int(self.labels_by_pid[pid]) for pid in self.pids])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        pid = Path(path).stem
        img = _load_pt_image(path, expected_channels=4)
        if self.train:
            img = self._augment(img)
        return {
            "image": img.contiguous(),
            "label": torch.tensor(float(self.labels_by_pid[pid]), dtype=torch.float32),
            "pid": pid,
        }

    def _augment(self, img: torch.Tensor) -> torch.Tensor:
        # Flip D/H/W independently
        flip_prob = float(self.aug_cfg.get("flip_prob", 0.5))
        for axis in (1, 2, 3):
            if random.random() < flip_prob:
                img = torch.flip(img, [axis])

        # Rotate in H-W plane
        rot90_prob = float(self.aug_cfg.get("rot90_prob", 0.3))
        if random.random() < rot90_prob:
            k = random.randint(0, 3)
            if k > 0:
                img = torch.rot90(img, k, [2, 3])

        # Intensity shift on DCE only
        shift_prob = float(self.aug_cfg.get("intensity_shift_prob", 0.3))
        shift_off = float(self.aug_cfg.get("intensity_shift_offset", 0.05))
        if random.random() < shift_prob:
            delta = random.uniform(-shift_off, shift_off)
            img[:3] = img[:3] + delta

        img[3] = (img[3] > 0.5).float()
        return img


class BalancedSampler(Sampler):
    def __init__(self, labels: np.ndarray):
        self.labels = np.array(labels)
        self.pos_idx = np.where(self.labels == 1)[0]
        self.neg_idx = np.where(self.labels == 0)[0]
        self.n_per_class = max(len(self.pos_idx), len(self.neg_idx))

    def __iter__(self):
        pos = np.random.choice(self.pos_idx, self.n_per_class, replace=True)
        neg = np.random.choice(self.neg_idx, self.n_per_class, replace=True)
        idx = np.concatenate([pos, neg])
        np.random.shuffle(idx)
        return iter(idx.tolist())

    def __len__(self):
        return 2 * self.n_per_class


def pad_collate_3d(batch):
    images = [b["image"] for b in batch]
    labels = torch.stack([b["label"] for b in batch])
    pids = [b["pid"] for b in batch]

    max_d = max(img.shape[1] for img in images)
    max_h = max(img.shape[2] for img in images)
    max_w = max(img.shape[3] for img in images)

    padded = []
    for img in images:
        pd_ = max_d - img.shape[1]
        ph = max_h - img.shape[2]
        pw = max_w - img.shape[3]
        img = F.pad(img, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2, pd_ // 2, pd_ - pd_ // 2))
        padded.append(img)

    return {
        "image": torch.stack(padded),
        "label": labels,
        "pid": pids,
    }


def build_loaders(train_paths, val_paths, labels_by_pid, cfg: HPCConfig, aug_cfg: Dict):
    train_ds = PCRTensorDataset(train_paths, labels_by_pid=labels_by_pid, train=True, aug_cfg=aug_cfg)
    val_ds = PCRTensorDataset(val_paths, labels_by_pid=labels_by_pid, train=False, aug_cfg=aug_cfg)

    sampler = BalancedSampler(train_ds.labels)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.BATCH_SIZE,
        sampler=sampler,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
        drop_last=True,
        collate_fn=pad_collate_3d,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
        collate_fn=pad_collate_3d,
    )
    return train_loader, val_loader


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        targets = targets.to(device=logits.device, dtype=logits.dtype)
        if targets.shape != logits.shape:
            if targets.numel() != logits.numel():
                raise ValueError(
                    f"Target/logit shape mismatch: targets={tuple(targets.shape)} logits={tuple(logits.shape)}"
                )
            targets = targets.reshape_as(logits)

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = torch.exp(-bce)
        loss = ((1 - p_t) ** self.gamma) * bce
        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            loss = alpha_t * loss
        return loss.mean()


def mixup_data(x, y, alpha=0.4):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    lam = max(lam, 1 - lam)
    idx = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1 - lam) * x[idx]
    return mixed_x, y, y[idx], lam


def mixup_criterion(criterion, logits, y_a, y_b, lam):
    return lam * criterion(logits, y_a) + (1 - lam) * criterion(logits, y_b)


def train_one_epoch(model, loader, optimizer, criterion, scaler, device, cfg: HPCConfig):
    model.train()
    total_loss = 0.0
    n = 0
    accum = max(1, int(cfg.ACCUM_STEPS))
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        img = batch["image"].to(device, non_blocking=True)
        lbl = batch["label"].to(device, non_blocking=True)

        with autocast(device_type="cuda", enabled=(scaler is not None)):
            if bool(cfg.USE_MIXUP):
                mixed, y_a, y_b, lam = mixup_data(img, lbl, alpha=0.4)
                logit = model(mixed).squeeze(-1)
                loss = mixup_criterion(criterion, logit, y_a, y_b, lam)
            else:
                logit = model(img).squeeze(-1)
                loss = criterion(logit, lbl)
            loss = loss / accum

        if scaler is not None:
            scaler.scale(loss).backward()
            if (step + 1) % accum == 0 or (step + 1) == len(loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(cfg.GRAD_CLIP_NORM))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        else:
            loss.backward()
            if (step + 1) % accum == 0 or (step + 1) == len(loader):
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(cfg.GRAD_CLIP_NORM))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * accum * img.size(0)
        n += img.size(0)

    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    n = 0
    all_logits, all_labels = [], []

    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        lbl = batch["label"].to(device, non_blocking=True)
        with autocast(device_type="cuda", enabled=True):
            logit = model(img).squeeze(-1)
        loss = criterion(logit, lbl)
        total_loss += loss.item() * img.size(0)
        n += img.size(0)
        all_logits.append(logit.detach().cpu())
        all_labels.append(lbl.detach().cpu())

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels).numpy().astype(int)
    probs = torch.sigmoid(logits).numpy()
    try:
        auc = roc_auc_score(labels, probs)
    except ValueError:
        auc = 0.5
    return total_loss / max(n, 1), auc, probs, labels


def run_single_phase_training(model, train_loader, val_loader, device, cfg: HPCConfig):
    focal_alpha = cfg.FOCAL_ALPHA
    criterion = FocalLoss(gamma=float(cfg.FOCAL_GAMMA), alpha=focal_alpha)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg.LEARNING_RATE),
        weight_decay=float(cfg.WEIGHT_DECAY),
    )
    warmup = LinearLR(optimizer, start_factor=0.01, total_iters=max(1, int(cfg.WARMUP_EPOCHS)))
    cosine = CosineAnnealingLR(
        optimizer,
        T_max=max(int(cfg.EPOCHS) - int(cfg.WARMUP_EPOCHS), 1),
        eta_min=float(cfg.MIN_LR),
    )
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[max(1, int(cfg.WARMUP_EPOCHS))])
    scaler = GradScaler("cuda") if device.type == "cuda" else None

    best_auc = 0.0
    best_state = None
    patience_ctr = 0

    for ep in range(1, int(cfg.EPOCHS) + 1):
        tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, scaler, device, cfg)
        va_loss, va_auc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        if va_auc > best_auc:
            best_auc = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1

        if ep == 1 or ep % 5 == 0:
            print(
                f"  Epoch {ep:3d}/{cfg.EPOCHS}  train_loss={tr_loss:.6e} "
                f"val_loss={va_loss:.6e} val_AUC={va_auc:.4f}"
            )

        if patience_ctr >= int(cfg.PATIENCE):
            print(f"  Early stopping at epoch {ep}")
            break

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
    return best_auc


def bootstrap_auc(labels, probs, n_boot=2000, ci=0.95):
    aucs = []
    rng = np.random.default_rng(42)
    n = len(labels)
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        if len(np.unique(labels[idx])) < 2:
            continue
        aucs.append(roc_auc_score(labels[idx], probs[idx]))
    aucs = np.array(aucs)
    lo = np.percentile(aucs, (1 - ci) / 2 * 100)
    hi = np.percentile(aucs, (1 + ci) / 2 * 100)
    return np.mean(aucs), lo, hi


def permutation_test_auc(labels, probs, n_perm=1000):
    true_auc = roc_auc_score(labels, probs)
    rng = np.random.default_rng(42)
    count = 0
    for _ in range(n_perm):
        perm_labels = rng.permutation(labels)
        if len(np.unique(perm_labels)) < 2:
            continue
        if roc_auc_score(perm_labels, probs) >= true_auc:
            count += 1
    return count / n_perm


def run_dataset(dataset: str):
    cfg = _dataset_cfg(dataset)
    profile = load_training_profile(__file__)
    apply_profile_to_cfg(cfg, profile)

    # Fairness + HPC constraints
    cfg.N_FOLDS = 5
    cfg.IN_CHANNELS = 4
    cfg.USE_PRETRAINED = False
    cfg.BATCH_SIZE = 1  # variable-size full-volume memory safety
    # Match other architectures for fair comparison (audit fix: was 5e-5, now 1e-4)
    cfg.LEARNING_RATE = 1e-4

    set_seed(int(cfg.SEED))
    _check_cuda()

    out_dir = Path(cfg.OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = Path(cfg.PREPROCESS_DIR)
    if not cache_dir.exists():
        raise SystemExit(f"ERROR: cache dir not found: {cache_dir}")

    all_files = sorted(str(p) for p in cache_dir.glob("*.pt"))
    if len(all_files) == 0:
        raise SystemExit(f"ERROR: no .pt files found in {cache_dir}")

    _check_cache_channels(cache_dir, expected_channels=int(cfg.IN_CHANNELS))
    labels, pids, labels_by_pid = _build_labels_from_metadata(cfg, all_files)
    all_files = [f for f in all_files if Path(f).stem in labels_by_pid]

    print(f"\nDataset={dataset} | Samples={len(all_files)} | pCR+={labels.sum()} | pCR-={(1 - labels).sum()}")
    print(f"Profile: {profile.get('_profile_path', '<defaults>')}")

    skf = StratifiedKFold(n_splits=int(cfg.N_FOLDS), shuffle=True, random_state=int(cfg.SEED))
    folds = list(skf.split(all_files, labels))

    device = torch.device("cuda")
    fold_results = []
    all_oof_probs = np.zeros(len(labels), dtype=np.float64)
    aug_cfg = profile.get("augmentations", {})

    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        print(f"\n{'#' * 60}")
        print(f"FOLD {fold_idx + 1}/{cfg.N_FOLDS}")
        print(f"Train={len(train_idx)} Val={len(val_idx)}")
        print(f"Train pCR+={labels[train_idx].sum()}  Val pCR+={labels[val_idx].sum()}")
        print(f"{'#' * 60}")

        train_paths = [all_files[i] for i in train_idx]
        val_paths = [all_files[i] for i in val_idx]
        train_loader, val_loader = build_loaders(train_paths, val_paths, labels_by_pid, cfg, aug_cfg)

        model = mamba_vision_T_3d(
            pretrained=False,
            in_chans=int(cfg.IN_CHANNELS),
            num_classes=1,
        ).to(device)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Model params: total={total_params:,} trainable={trainable_params:,}")

        best_val_auc = run_single_phase_training(model, train_loader, val_loader, device, cfg)
        criterion = FocalLoss(gamma=float(cfg.FOCAL_GAMMA), alpha=cfg.FOCAL_ALPHA)
        _, final_auc, probs, _ = evaluate(model, val_loader, criterion, device)
        all_oof_probs[val_idx] = probs

        fold_results.append(
            {
                "fold": fold_idx + 1,
                "best_val_auc": float(best_val_auc),
                "final_auc": float(final_auc),
                "val_pids": pids[val_idx].tolist(),
            }
        )

        ckpt_path = out_dir / f"mambavision_l2_3d_fold{fold_idx + 1}.pt"
        torch.save(model.state_dict(), ckpt_path)
        print(f"Fold {fold_idx + 1} Final AUC: {final_auc:.4f}")

    aucs = [r["final_auc"] for r in fold_results]
    oof_auc = roc_auc_score(labels, all_oof_probs)
    _, lo, hi = bootstrap_auc(labels, all_oof_probs)
    p_val = permutation_test_auc(labels, all_oof_probs, n_perm=1000)

    print(f"\n{'=' * 60}")
    print(f"CV Mean AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
    print(f"OOF AUC: {oof_auc:.4f}")
    print(f"Bootstrap 95% CI: [{lo:.4f}, {hi:.4f}]")
    print(f"Permutation p-value: {p_val:.4f}")

    summary = {
        "timestamp": datetime.now().isoformat(),
        "model": "MambaVision_L2_3D",
        "strategy": "Single-phase end-to-end training (mirrors Swin train_v2 profile)",
        "dataset": dataset,
        "n_samples": int(len(labels)),
        "n_pcr_pos": int(labels.sum()),
        "n_pcr_neg": int((1 - labels).sum()),
        "n_folds": int(cfg.N_FOLDS),
        "fold_results": fold_results,
        "fold_aucs": aucs,
        "mean_auc": float(np.mean(aucs)),
        "std_auc": float(np.std(aucs)),
        "oof_auc": float(oof_auc),
        "bootstrap_ci_95": [float(lo), float(hi)],
        "permutation_p": float(p_val),
        "config": {
            "batch_size": int(cfg.BATCH_SIZE),
            "effective_batch_size": int(cfg.BATCH_SIZE) * int(cfg.ACCUM_STEPS),
            "epochs": int(cfg.EPOCHS),
            "learning_rate": float(cfg.LEARNING_RATE),
            "weight_decay": float(cfg.WEIGHT_DECAY),
            "focal_gamma": float(cfg.FOCAL_GAMMA),
            "focal_alpha": cfg.FOCAL_ALPHA,
            "accum_steps": int(cfg.ACCUM_STEPS),
            "warmup_epochs": int(cfg.WARMUP_EPOCHS),
            "min_lr": float(cfg.MIN_LR),
            "mixup": bool(cfg.USE_MIXUP),
            "profile": profile.get("_profile_path", "<defaults>"),
            "pretrained": False,
            "in_channels": int(cfg.IN_CHANNELS),
        },
    }

    summary_path = out_dir / "mambavision_l2_3d_results.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    oof_path = out_dir / "oof_mambavision_l2_3d_predictions.json"
    oof_data = {
        pids[i]: {
            "label": int(labels[i]),
            "prob": float(all_oof_probs[i]),
        }
        for i in range(len(labels))
    }
    with open(oof_path, "w", encoding="utf-8") as f:
        json.dump(oof_data, f, indent=2)

    print(f"\nResults saved: {summary_path}")
    print(f"OOF predictions saved: {oof_path}")


def main():
    parser = argparse.ArgumentParser(description="MambaVision-L2 3D HPC trainer")
    parser.add_argument("--dataset", choices=["spy1", "spy2", "duke"], required=True)
    args = parser.parse_args()
    run_dataset(args.dataset)


if __name__ == "__main__":
    main()
