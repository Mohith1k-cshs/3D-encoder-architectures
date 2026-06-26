"""train_v2.py — Unified single-phase HAT_Net training for fair comparison.

This training path is intentionally aligned with the ResNet18 and CvT3D
setups: one end-to-end phase with balanced sampling, focal loss,
gradient accumulation, warmup+cosine schedule, and early stopping.
"""

import os, sys, json, copy, warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy('file_system')
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import pandas as pd
import random
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

from config import CFG
from model import HATNetPCRClassifier, count_params
from dataset import build_loaders

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from training_profile import load_training_profile, apply_profile_to_cfg

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════
#  Focal Loss
# ═══════════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        # Focal loss must consume raw logits (no sigmoid before this call).
        targets = targets.to(device=logits.device, dtype=logits.dtype)
        if targets.shape != logits.shape:
            if targets.numel() != logits.numel():
                raise ValueError(
                    f"Target/logit shape mismatch: targets={tuple(targets.shape)} logits={tuple(logits.shape)}"
                )
            targets = targets.reshape_as(logits)
        if torch.any((targets < 0.0) | (targets > 1.0)):
            raise ValueError(
                f"Binary targets must be in [0,1]. Got min={targets.min().item():.4f}, max={targets.max().item():.4f}"
            )

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = torch.exp(-bce)
        loss = ((1 - p_t) ** self.gamma) * bce
        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            loss = alpha_t * loss
        return loss.mean()


def _resolve_focal_alpha(cfg):
    alpha = getattr(cfg, "FOCAL_ALPHA", None)
    if alpha is None:
        return None
    alpha = float(alpha)
    if not (0.0 < alpha < 1.0):
        print(f"  WARN: invalid FOCAL_ALPHA={alpha}; expected (0,1). Using unweighted focal loss.")
        return None
    return alpha


# ═══════════════════════════════════════════════════════════════
#  Mixup
# ═══════════════════════════════════════════════════════════════

def mixup_data(x, y, alpha=0.4):
    """Apply mixup to a batch.  Returns mixed_x, y_a, y_b, lam."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    lam = max(lam, 1 - lam)          # keep lam >= 0.5 for stability
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    return mixed_x, y, y[index], lam


def mixup_criterion(criterion, logit, y_a, y_b, lam):
    return lam * criterion(logit, y_a) + (1 - lam) * criterion(logit, y_b)


# ═══════════════════════════════════════════════════════════════
#  Training with gradient accumulation + mixup
# ═══════════════════════════════════════════════════════════════

ACCUM_STEPS = 4
WARMUP_EPOCHS = 3
MIN_LR = 1e-6


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

def train_one_epoch(model, loader, optimizer, criterion, scaler, device,
                    use_mixup=True, accumulate=True):
    model.train()
    total_loss = 0.0
    n = 0
    accum = ACCUM_STEPS if accumulate else 1
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        img = batch["image"].to(device, non_blocking=True)
        lbl = batch["label"].to(device, non_blocking=True)

        with autocast(device_type="cuda", enabled=(scaler is not None)):
            if use_mixup and model.training:
                mixed_img, y_a, y_b, lam = mixup_data(img, lbl, alpha=0.4)
                logit = model(mixed_img)
                loss = mixup_criterion(criterion, logit, y_a, y_b, lam)
            else:
                logit = model(img)
                loss = criterion(logit, lbl)
            loss = loss / accum         # scale for accumulation

        if scaler is not None:
            scaler.scale(loss).backward()
            if (step + 1) % accum == 0 or (step + 1) == len(loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        else:
            loss.backward()
            if (step + 1) % accum == 0 or (step + 1) == len(loader):
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * accum * img.size(0)    # unscale for logging
        n += img.size(0)
    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_logits, all_labels = [], []
    n = 0
    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        lbl = batch["label"].to(device, non_blocking=True)
        with autocast(device_type="cuda", enabled=True):
            logit = model(img)
        loss = criterion(logit, lbl)
        total_loss += loss.item() * img.size(0)
        all_logits.append(logit.cpu())
        all_labels.append(lbl.cpu())
        n += img.size(0)

    probs = torch.sigmoid(torch.cat(all_logits)).numpy()
    labels = torch.cat(all_labels).numpy().astype(int)
    try:
        auc = roc_auc_score(labels, probs)
    except ValueError:
        auc = 0.5
    return total_loss / max(n, 1), auc, probs, labels


# ═══════════════════════════════════════════════════════════════
#  Unified single-phase training
# ═══════════════════════════════════════════════════════════════

def run_single_phase_training(model, train_loader, val_loader, device, cfg):
    """Train all layers end-to-end with unified settings."""
    for p in model.parameters():
        p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n  Trainable params: {trainable:,}")

    focal_alpha = _resolve_focal_alpha(cfg)
    criterion = FocalLoss(gamma=cfg.FOCAL_GAMMA, alpha=focal_alpha)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    warmup = LinearLR(optimizer, start_factor=0.01,
                      total_iters=max(1, cfg.WARMUP_EPOCHS))
    cosine = CosineAnnealingLR(
        optimizer,
        T_max=max(cfg.EPOCHS - cfg.WARMUP_EPOCHS, 1),
        eta_min=cfg.MIN_LR,
    )
    scheduler = SequentialLR(
        optimizer,
        [warmup, cosine],
        milestones=[max(1, cfg.WARMUP_EPOCHS)],
    )
    scaler = GradScaler("cuda") if device.type == "cuda" else None

    n_epochs = cfg.EPOCHS
    print(f"\n{'='*60}")
    print(f"  Single-phase end-to-end training  ({n_epochs} epochs)")
    print(f"{'='*60}")

    best_auc = 0.0
    best_state = None
    patience_ctr = 0

    for ep in range(1, n_epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, criterion,
                               scaler, device, use_mixup=cfg.USE_MIXUP, accumulate=True)
        val_loss, val_auc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = copy.deepcopy(model.state_dict())
            patience_ctr = 0
        else:
            patience_ctr += 1

        if ep % 5 == 0 or ep == 1:
            print(f"  Epoch {ep:3d}/{n_epochs}  loss: {loss:.6e}  "
                  f"val_loss: {val_loss:.6e}  val_AUC: {val_auc:.4f}")

        if patience_ctr >= cfg.PATIENCE:
            print(f"  Early stopping at epoch {ep}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  Best validation AUC: {best_auc:.4f}")
    return best_auc


# ═══════════════════════════════════════════════════════════════
#  Statistics
# ═══════════════════════════════════════════════════════════════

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


# ═══════════════════════════════════════════════════════════════
#  Checkpoint helpers
# ═══════════════════════════════════════════════════════════════

_CKPT_FILE = "training_v2_checkpoint.pt"


def _build_labels_from_metadata(cfg, all_files):
    """Build labels/pids from metadata CSV for tensor-only cache files."""
    if not hasattr(cfg, "METADATA_CSV"):
        raise ValueError("CFG.METADATA_CSV is required for tensor-only cache format")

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
            pids.append(pid)
            labels.append(int(label_map[pid]))

    if not pids:
        raise ValueError("No labeled patients matched PREPROCESS_DIR and METADATA_CSV")

    return np.array(labels), np.array(pids), label_map

def save_progress(cfg, fold, phase, model, fold_results, oof_probs, **extra):
    state = {
        "fold": fold, "phase": phase,
        "model_state": model.state_dict(),
        "fold_results": fold_results,
        "oof_probs": oof_probs.tolist() if isinstance(oof_probs, np.ndarray) else oof_probs,
    }
    state.update(extra)
    torch.save(state, os.path.join(cfg.OUTPUT_DIR, _CKPT_FILE))
    print(f"  [checkpoint saved] fold {fold + 1}, phase={phase}")

def load_progress(cfg):
    path = os.path.join(cfg.OUTPUT_DIR, _CKPT_FILE)
    if os.path.exists(path):
        return torch.load(path, map_location="cpu", weights_only=False)
    return None


# ═══════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════

def main():
    cfg = CFG
    profile = load_training_profile(__file__)
    apply_profile_to_cfg(cfg, profile)

    global ACCUM_STEPS, WARMUP_EPOCHS, MIN_LR
    ACCUM_STEPS = int(getattr(cfg, "ACCUM_STEPS", ACCUM_STEPS))
    WARMUP_EPOCHS = int(getattr(cfg, "WARMUP_EPOCHS", WARMUP_EPOCHS))
    MIN_LR = float(getattr(cfg, "MIN_LR", MIN_LR))

    cfg.EPOCHS = int(getattr(cfg, "EPOCHS", 100))
    cfg.LEARNING_RATE = float(getattr(cfg, "LEARNING_RATE", 1e-4))
    cfg.PATIENCE = int(getattr(cfg, "PATIENCE", 20))
    cfg.USE_MIXUP = bool(getattr(cfg, "USE_MIXUP", False))

    set_seed(int(getattr(cfg, "SEED", 42)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Unified training profile: {profile.get('_profile_path')}")
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    # ── gather data ──
    pt_dir = cfg.PREPROCESS_DIR
    all_files = sorted([os.path.join(pt_dir, f) for f in os.listdir(pt_dir)
                        if f.endswith(".pt")])
    print(f"Found {len(all_files)} preprocessed samples")

    labels, pids, labels_by_pid = _build_labels_from_metadata(cfg, all_files)
    # Keep only files with metadata labels (tensor-only cache compatibility)
    all_files = [f for f in all_files if Path(f).stem in labels_by_pid]
    print(f"Class distribution: pCR+ = {labels.sum()}, pCR- = {(1 - labels).sum()}")

    skf = StratifiedKFold(n_splits=cfg.N_FOLDS, shuffle=True, random_state=cfg.SEED)
    folds = list(skf.split(all_files, labels))

    # ──────────────────────────────────────────────────────────
    #  Resume logic
    # ──────────────────────────────────────────────────────────
    ckpt = load_progress(cfg)
    if ckpt is not None:
        resume_fold  = ckpt["fold"]
        resume_phase = ckpt["phase"]
        fold_results = ckpt["fold_results"]
        all_oof_probs = np.array(ckpt["oof_probs"])
        if resume_phase == "fold_done":
            resume_fold += 1
            resume_phase = "none"
        print(f"\n  *** Resuming: fold {resume_fold + 1}, "
              f"after phase={resume_phase} ***\n")
    else:
        resume_fold  = 0
        resume_phase = "none"
        fold_results = []
        all_oof_probs = np.zeros(len(labels))

    if resume_fold >= cfg.N_FOLDS:
        print("  All folds already completed – skipping to results.\n")

    # ──────────────────────────────────────────────────────────
    #  5-Fold CV: unified single-phase training
    # ──────────────────────────────────────────────────────────
    for fold_idx in range(resume_fold, cfg.N_FOLDS):
        train_idx, val_idx = folds[fold_idx]
        print(f"\n{'#'*60}")
        print(f"  FOLD {fold_idx + 1}/{cfg.N_FOLDS}")
        print(f"  Train: {len(train_idx)}  Val: {len(val_idx)}")
        print(f"  Train pCR+: {labels[train_idx].sum()}  "
              f"Val pCR+: {labels[val_idx].sum()}")
        print(f"{'#'*60}")

        train_paths = [all_files[i] for i in train_idx]
        val_paths   = [all_files[i] for i in val_idx]
        train_loader, val_loader = build_loaders(
            train_paths, val_paths,
            batch_size=cfg.BATCH_SIZE,
            labels_by_pid=labels_by_pid,
        )

        is_resume = (fold_idx == resume_fold and resume_phase != "none")

        model = HATNetPCRClassifier(
            in_channels=cfg.IN_CHANNELS,
            dims=tuple(getattr(cfg, "HAT_DIMS", (48, 96, 240, 384))),
            head_dim=int(getattr(cfg, "HAT_HEAD_DIM", 48)),
            expansions=tuple(getattr(cfg, "HAT_EXPANSIONS", (8, 8, 4, 4))),
            grid_sizes=tuple(getattr(cfg, "HAT_GRID_SIZES", (2, 2, 2, 1))),
            ds_ratios=tuple(getattr(cfg, "HAT_DS_RATIOS", (2, 2, 2, 1))),
            depths=tuple(getattr(cfg, "HAT_DEPTHS", (2, 2, 6, 3))),
            kernel_sizes=tuple(getattr(cfg, "HAT_KERNEL_SIZES", (3, 3, 3, 3))),
            drop_rate=float(getattr(cfg, "DROP_RATE", 0.1)),
            drop_path_rate=float(getattr(cfg, "DROP_PATH_RATE", 0.2)),
            proj_dim=128,
            dropout=0.3,
        ).to(device)

        skip_train = False
        best_val_auc = 0.0

        if is_resume:
            model.load_state_dict(ckpt["model_state"])
            model = model.to(device)
            skip_train = resume_phase == "train"
            best_val_auc = ckpt.get("best_val_auc", 0.0)
            print(f"  Restored checkpoint → skip_train={skip_train}")

        total, trainable = count_params(model)
        print(f"  Model params: {total:,} total, {trainable:,} trainable")

        if not skip_train:
            best_val_auc = run_single_phase_training(model, train_loader, val_loader, device, cfg)
            save_progress(
                cfg,
                fold_idx,
                "train",
                model,
                fold_results,
                all_oof_probs,
                best_val_auc=best_val_auc,
            )

        # Final evaluation
        criterion = FocalLoss(gamma=cfg.FOCAL_GAMMA, alpha=_resolve_focal_alpha(cfg))
        _, final_auc, probs, _ = evaluate(model, val_loader, criterion, device)
        all_oof_probs[val_idx] = probs

        fold_results.append({
            "fold": fold_idx + 1,
            "best_val_auc": best_val_auc,
            "final_auc": final_auc,
            "val_pids": pids[val_idx].tolist(),
        })
        print(f"\n  Fold {fold_idx + 1} Final AUC: {final_auc:.4f}")

        ckpt_path = os.path.join(cfg.OUTPUT_DIR, f"hatnet_v2_fold{fold_idx + 1}.pt")
        torch.save(model.state_dict(), ckpt_path)
        save_progress(cfg, fold_idx, "fold_done", model, fold_results, all_oof_probs)

    # ──────────────────────────────────────────────────────────
    #  Aggregate
    # ──────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  CROSS-VALIDATION RESULTS (v2)")
    print(f"{'='*60}")
    aucs = [r["final_auc"] for r in fold_results]
    for r in fold_results:
        best_val_auc = r.get("best_val_auc", r.get("final_auc", 0.0))
        print(f"  Fold {r['fold']}: AUC = {r['final_auc']:.4f}  "
              f"(best_val={best_val_auc:.3f})")
    print(f"  Mean AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")

    oof_auc = roc_auc_score(labels, all_oof_probs)
    mean_boot, lo, hi = bootstrap_auc(labels, all_oof_probs)
    print(f"\n  OOF AUC: {oof_auc:.4f}")
    print(f"  Bootstrap 95% CI: [{lo:.4f}, {hi:.4f}]")

    p_val = permutation_test_auc(labels, all_oof_probs, n_perm=1000)
    print(f"  Permutation p-value: {p_val:.4f}")

    summary = {
        "timestamp": datetime.now().isoformat(),
        "model": "HATNetPCR_v2_UnifiedSinglePhase",
        "strategy": "Single-phase end-to-end training with unified profile",
        "n_samples": len(labels),
        "n_pcr_pos": int(labels.sum()),
        "n_pcr_neg": int((1 - labels).sum()),
        "n_folds": cfg.N_FOLDS,
        "fold_results": fold_results,
        "fold_aucs": aucs,
        "mean_auc": float(np.mean(aucs)),
        "std_auc": float(np.std(aucs)),
        "oof_auc": float(oof_auc),
        "bootstrap_ci_95": [float(lo), float(hi)],
        "permutation_p": float(p_val),
        "config": {
            "hat_dims": list(getattr(cfg, "HAT_DIMS", (48, 96, 240, 384))),
            "hat_depths": list(getattr(cfg, "HAT_DEPTHS", (2, 2, 6, 3))),
            "batch_size": cfg.BATCH_SIZE,
            "effective_batch_size": cfg.BATCH_SIZE * ACCUM_STEPS,
            "epochs": cfg.EPOCHS,
            "learning_rate": cfg.LEARNING_RATE,
            "focal_gamma": cfg.FOCAL_GAMMA,
            "focal_alpha": _resolve_focal_alpha(cfg),
            "drop_path_rate": cfg.DROP_PATH_RATE,
            "mixup_alpha": 0.4,
        },
    }
    summary_path = os.path.join(cfg.OUTPUT_DIR, "hatnet_v2_results.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Results saved to {summary_path}")

    oof_path = os.path.join(cfg.OUTPUT_DIR, "oof_v2_predictions.json")
    oof_data = {pids[i]: {"label": int(labels[i]), "prob": float(all_oof_probs[i])}
                for i in range(len(labels))}
    with open(oof_path, "w") as f:
        json.dump(oof_data, f, indent=2)
    print(f"  OOF predictions saved to {oof_path}")


if __name__ == "__main__":
    main()
