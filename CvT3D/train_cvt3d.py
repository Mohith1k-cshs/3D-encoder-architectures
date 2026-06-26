"""
CvT3D training over shared preprocessed cache (.pt tensors) with 5-fold CV.

Consumes:
  /common/doutlab/Vision3D_models/preprocessed/{ispy1,ispy2,duke}

Labels are read from CFG.METADATA_CSV using pid stem from each .pt file.
"""

import json
import os
import copy
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from config import CFG
from model_cvt3d import build_model, count_params
from dataset_cvt3d import build_loaders_cvt

import sys
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from training_profile import load_training_profile, apply_profile_to_cfg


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
        print(f"WARN: invalid FOCAL_ALPHA={alpha}; expected (0,1). Using unweighted focal loss.")
        return None
    return alpha


def _build_labels_from_metadata(cfg, all_files):
    meta = pd.read_csv(cfg.METADATA_CSV)
    if "pid" not in meta.columns or "pCR" not in meta.columns:
        raise ValueError(f"Metadata must contain pid,pCR columns: {cfg.METADATA_CSV}")

    if "dataset" in meta.columns and hasattr(cfg, "DATASET"):
        meta = meta[meta["dataset"].astype(str) == str(cfg.DATASET)]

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


def train_one_epoch(model, loader, optimizer, criterion, scaler, device, accum_steps=1):
    model.train()
    total_loss = 0.0
    n = 0
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader):
        img = batch["image"].to(device, non_blocking=True)
        lbl = batch["label"].to(device, non_blocking=True)

        with autocast(device_type="cuda", enabled=(scaler is not None)):
            logits = model(img)
            loss = criterion(logits, lbl)
            loss = loss / max(1, accum_steps)

        if scaler is not None:
            scaler.scale(loss).backward()
            if (step + 1) % max(1, accum_steps) == 0 or (step + 1) == len(loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        else:
            loss.backward()
            if (step + 1) % max(1, accum_steps) == 0 or (step + 1) == len(loader):
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * max(1, accum_steps) * img.size(0)
        n += img.size(0)
    return total_loss / max(1, n)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_logits, all_labels = [], []
    n = 0
    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        lbl = batch["label"].to(device, non_blocking=True)
        with autocast(device_type="cuda", enabled=(device.type == "cuda")):
            logits = model(img)
        loss = criterion(logits, lbl)
        total_loss += loss.item() * img.size(0)
        all_logits.append(logits.detach().cpu())
        all_labels.append(lbl.detach().cpu())
        n += img.size(0)

    probs = torch.sigmoid(torch.cat(all_logits)).numpy()
    labels = torch.cat(all_labels).numpy().astype(int)
    try:
        auc = roc_auc_score(labels, probs)
    except ValueError:
        auc = 0.5
    return total_loss / max(1, n), auc, probs, labels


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
    return float(np.mean(aucs)), float(lo), float(hi)


def permutation_test_auc(labels, probs, n_perm=1000):
    true_auc = roc_auc_score(labels, probs)
    rng = np.random.default_rng(42)
    count = 0
    for _ in range(n_perm):
        y = rng.permutation(labels)
        if len(np.unique(y)) < 2:
            continue
        if roc_auc_score(y, probs) >= true_auc:
            count += 1
    return float(count / n_perm)


def main():
    cfg = CFG
    profile = load_training_profile(__file__)
    apply_profile_to_cfg(cfg, profile)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Unified training profile: {profile.get('_profile_path')}")

    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    all_files = sorted([str(Path(cfg.PREPROCESS_DIR) / f)
                        for f in os.listdir(cfg.PREPROCESS_DIR)
                        if f.endswith(".pt")])
    print(f"Found {len(all_files)} preprocessed samples")

    labels, pids, labels_by_pid = _build_labels_from_metadata(cfg, all_files)
    all_files = [f for f in all_files if Path(f).stem in labels_by_pid]
    print(f"Class distribution: pCR+={int(labels.sum())}, pCR-={int((1 - labels).sum())}")

    skf = StratifiedKFold(
        n_splits=getattr(cfg, "N_FOLDS", 5),
        shuffle=True,
        random_state=getattr(cfg, "SEED", 42),
    )
    folds = list(skf.split(all_files, labels))

    n_epochs = int(getattr(cfg, "CVT_EPOCHS", 100))
    lr = float(getattr(cfg, "CVT_LR", 1e-4))
    wd = float(getattr(cfg, "WEIGHT_DECAY", 1e-4))
    patience = int(getattr(cfg, "PATIENCE", 20))
    accum_steps = int(getattr(cfg, "ACCUM_STEPS", 4))
    warmup_epochs = int(getattr(cfg, "WARMUP_EPOCHS", 3))
    min_lr = float(getattr(cfg, "MIN_LR", 1e-6))

    fold_results = []
    all_oof_probs = np.zeros(len(labels), dtype=float)

    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        print("\n" + "#" * 60)
        print(f"FOLD {fold_idx + 1}/{len(folds)}")
        print(f"Train={len(train_idx)}  Val={len(val_idx)}")
        print(f"Train pCR+={int(labels[train_idx].sum())}  Val pCR+={int(labels[val_idx].sum())}")
        print("#" * 60)

        train_paths = [all_files[i] for i in train_idx]
        val_paths = [all_files[i] for i in val_idx]

        train_loader, val_loader = build_loaders_cvt(
            train_paths,
            val_paths,
            batch_size=getattr(cfg, "BATCH_SIZE", 1),
            labels_by_pid=labels_by_pid,
        )

        model = build_model(cfg).to(device)
        total_params, train_params = count_params(model)
        print(f"Model params: {total_params:,} total, {train_params:,} trainable")

        criterion = FocalLoss(
            gamma=float(getattr(cfg, "FOCAL_GAMMA", 2.0)),
            alpha=_resolve_focal_alpha(cfg),
        )

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        warmup = LinearLR(optimizer, start_factor=0.01, total_iters=max(1, warmup_epochs))
        cosine = CosineAnnealingLR(
            optimizer,
            T_max=max(n_epochs - warmup_epochs, 1),
            eta_min=min_lr,
        )
        scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[max(1, warmup_epochs)])
        scaler = GradScaler("cuda") if device.type == "cuda" else None

        best_auc = 0.0
        best_state = None
        patience_ctr = 0

        for ep in range(1, n_epochs + 1):
            tr_loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                scaler,
                device,
                accum_steps=accum_steps,
            )
            va_loss, va_auc, _, _ = evaluate(model, val_loader, criterion, device)
            scheduler.step()

            if va_auc > best_auc:
                best_auc = va_auc
                best_state = copy.deepcopy(model.state_dict())
                patience_ctr = 0
            else:
                patience_ctr += 1

            if ep % 5 == 0 or ep == 1:
                print(
                    f"Epoch {ep:3d}/{n_epochs}  "
                    f"train_loss={tr_loss:.6e}  val_loss={va_loss:.6e}  val_auc={va_auc:.4f}"
                )

            if patience_ctr >= patience:
                print(f"Early stopping at epoch {ep}")
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        _, final_auc, probs, _ = evaluate(model, val_loader, criterion, device)
        all_oof_probs[val_idx] = probs

        fold_results.append({
            "fold": fold_idx + 1,
            "best_val_auc": float(best_auc),
            "final_auc": float(final_auc),
            "val_pids": pids[val_idx].tolist(),
        })

        ckpt_path = Path(cfg.OUTPUT_DIR) / f"cvt3d_fold{fold_idx + 1}.pt"
        torch.save(model.state_dict(), ckpt_path)
        print(f"Fold {fold_idx + 1} final AUC: {final_auc:.4f}")

    print("\n" + "=" * 60)
    print("CvT3D CROSS-VALIDATION RESULTS")
    print("=" * 60)
    aucs = [r["final_auc"] for r in fold_results]
    for r in fold_results:
        print(f"Fold {r['fold']}: AUC={r['final_auc']:.4f} (best={r['best_val_auc']:.4f})")
    print(f"Mean AUC: {float(np.mean(aucs)):.4f} ± {float(np.std(aucs)):.4f}")

    oof_auc = float(roc_auc_score(labels, all_oof_probs))
    mean_boot, lo, hi = bootstrap_auc(labels, all_oof_probs)
    p_val = permutation_test_auc(labels, all_oof_probs)
    print(f"OOF AUC: {oof_auc:.4f}")
    print(f"Bootstrap 95% CI: [{lo:.4f}, {hi:.4f}]")
    print(f"Permutation p-value: {p_val:.4f}")

    summary = {
        "timestamp": datetime.now().isoformat(),
        "model": "CvT3D_4ch",
        "n_samples": int(len(labels)),
        "n_pcr_pos": int(labels.sum()),
        "n_pcr_neg": int((1 - labels).sum()),
        "n_folds": int(getattr(cfg, "N_FOLDS", 5)),
        "fold_results": fold_results,
        "fold_aucs": aucs,
        "mean_auc": float(np.mean(aucs)),
        "std_auc": float(np.std(aucs)),
        "oof_auc": oof_auc,
        "bootstrap_ci_95": [lo, hi],
        "permutation_p": p_val,
        "config": {
            "batch_size": int(getattr(cfg, "BATCH_SIZE", 1)),
            "epochs": n_epochs,
            "lr": lr,
            "weight_decay": wd,
            "focal_gamma": float(getattr(cfg, "FOCAL_GAMMA", 2.0)),
            "focal_alpha": _resolve_focal_alpha(cfg),
            "cvt_dims": list(getattr(cfg, "CVT_DIMS", (64, 128, 256))),
            "cvt_depths": list(getattr(cfg, "CVT_DEPTHS", (1, 2, 8))),
            "cvt_heads": list(getattr(cfg, "CVT_NUM_HEADS", (1, 4, 8))),
            "cvt_input_size": list(getattr(cfg, "CVT_INPUT_SIZE", (64, 64, 64))),
            "cvt_tumor_margin": int(getattr(cfg, "CVT_TUMOR_MARGIN", 10)),
        },
    }

    out_dir = Path(cfg.OUTPUT_DIR)
    with open(out_dir / "cvt3d_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    oof_data = {
        pids[i]: {"label": int(labels[i]), "prob": float(all_oof_probs[i])}
        for i in range(len(labels))
    }
    with open(out_dir / "cvt3d_oof_predictions.json", "w") as f:
        json.dump(oof_data, f, indent=2)

    print(f"Results saved to: {out_dir / 'cvt3d_results.json'}")


if __name__ == "__main__":
    main()
