"""
trainer.py — Class-balanced 3D DenseNet-121 training for pCR prediction.

Mirrors 3D-ResNet18/trainer_v2.py with DenseNet121Classifier:
  1. BalancedSampler — over-samples minority pCR+ class
  2. Class-Balanced Focal Loss [Cui et al., CVPR 2019] replaces BCE
  3. Mixup augmentation [Zhang et al., ICLR 2018]
  4. Gradient accumulation (effective batch size = 32)
  5. Gradient clipping (max_norm = 1.0)
  6. Test-Time Augmentation (TTA) — 8× flip ensemble
  7. Linear warmup (3 ep) + cosine annealing
"""

import os, sys, json, time, copy, math, warnings, random
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from pathlib import Path
from typing import Dict, List

warnings.filterwarnings("ignore")

# ── Import config: prefer HPC cache paths ──
try:
    from config import HPCGPUConfigISPY1
    _CFG_SOURCE = "config.HPCGPUConfigISPY1"
except ImportError:
    from config import Config
    _CFG_SOURCE = "config.Config"

from dataset import PKMapDataset, compute_fold_stats, load_clinical_labels, pad_collate_fn
from model import DenseNet121Classifier, build_model

# Shared profile loader (repo root)
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from training_profile import load_training_profile, apply_profile_to_cfg

# ── Hyperparameters ────────────────────────────────────────────────
ACCUM_STEPS    = 4       # overridden by shared profile when available
WARMUP_EPOCHS  = 3       # overridden by shared profile when available
CB_BETA        = 0.9999  # effective number beta  [1]
LABEL_SMOOTH   = 0.0     # unified profile requires 0.0
TTA_FLIPS      = 8       # 2^3 flip augmentations at test time
MIXUP_ALPHA    = 0.4     # mixup interpolation beta distribution


# ═══════════════════════════════════════════════════════════════════════
#  Balanced Sampler  [3]
# ═══════════════════════════════════════════════════════════════════════

class BalancedSampler(Sampler):
    """
    Over-samples minority class so every epoch sees equal class counts.
    """
    def __init__(self, labels: np.ndarray):
        self.pos = np.where(labels == 1)[0]
        self.neg = np.where(labels == 0)[0]
        self.n_per_class = max(len(self.pos), len(self.neg))
        self.n_per_class = max(self.n_per_class, 1)

    def __iter__(self):
        pos = list(self.pos)
        neg = list(self.neg)
        while len(pos) < self.n_per_class:
            pos.append(pos[0])
        while len(neg) < self.n_per_class:
            neg.append(neg[0])
        indices = []
        for i in range(self.n_per_class):
            indices.append(pos[i % len(pos)])
            indices.append(neg[i % len(neg)])
        return iter(indices)

    def __len__(self):
        return self.n_per_class * 2


# ═══════════════════════════════════════════════════════════════════════
#  Class-Balanced Focal Loss  [1, 4]
# ═══════════════════════════════════════════════════════════════════════

class ClassBalancedFocalLoss(nn.Module):
    """
    Focal loss with optional effective-number-of-samples re-weighting
    and label smoothing.

    Weight per class: α_c = C × (1/E_c) / Σ(1/E_j)
    where  E_n = (1 − β^n) / (1 − β)   [1, Eq. 2]

    IMPORTANT: When used with BalancedSampler (which already equalises
    class counts), set use_class_weight=False to avoid double
    over-correction (Buda et al., Neural Networks 2018).
    """

    def __init__(self, n_pos, n_neg, gamma=2.0, beta=0.9999,
                 label_smoothing=0.05, use_class_weight=True):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

        if use_class_weight:
            eff_pos = (1.0 - beta ** n_pos) / (1.0 - beta)
            eff_neg = (1.0 - beta ** n_neg) / (1.0 - beta)
            w_pos, w_neg = 1.0 / eff_pos, 1.0 / eff_neg
            s = w_pos + w_neg
            self.register_buffer("alpha_pos", torch.tensor(2.0 * w_pos / s))
            self.register_buffer("alpha_neg", torch.tensor(2.0 * w_neg / s))
        else:
            self.register_buffer("alpha_pos", torch.tensor(1.0))
            self.register_buffer("alpha_neg", torch.tensor(1.0))

    def forward(self, logits, targets):
        logits  = logits.view(-1)
        targets = targets.view(-1)
        hard = (targets > 0.5).float()
        if self.label_smoothing > 0:
            targets_sm = targets * (1 - self.label_smoothing) \
                         + 0.5 * self.label_smoothing
        else:
            targets_sm = targets
        bce   = F.binary_cross_entropy_with_logits(
            logits, targets_sm, reduction="none")
        p_t   = torch.exp(-bce)
        focal = (1.0 - p_t) ** self.gamma
        alpha_t = self.alpha_pos * hard + self.alpha_neg * (1.0 - hard)
        return (alpha_t * focal * bce).mean()


# ═══════════════════════════════════════════════════════════════════════
#  Mixup  [2]
# ═══════════════════════════════════════════════════════════════════════

def mixup_data(x, y, alpha=MIXUP_ALPHA):
    """Apply mixup.  Returns mixed_x, y_a, y_b, lam."""
    lam = max(np.random.beta(alpha, alpha), 0.5) if alpha > 0 else 1.0
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def mixup_criterion(criterion, logit, y_a, y_b, lam):
    return lam * criterion(logit, y_a) + (1 - lam) * criterion(logit, y_b)


# ═══════════════════════════════════════════════════════════════════════
#  Training loop with gradient accumulation + mixup
# ═══════════════════════════════════════════════════════════════════════

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def train_one_epoch(model, loader, loss_fn, optimizer, device, scaler,
                    use_mixup=True):
    """Train one epoch with gradient accumulation and optional mixup."""
    model.train()
    total_loss = 0.0
    n = 0
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with autocast(device_type="cuda", enabled=(scaler is not None)):
            if use_mixup:
                mixed, y_a, y_b, lam = mixup_data(images, labels)
                logits, _ = model(mixed)
                logits = logits.squeeze(-1)        # (B,)
                loss = mixup_criterion(loss_fn, logits, y_a, y_b, lam)
            else:
                logits, _ = model(images)
                logits = logits.squeeze(-1)
                loss = loss_fn(logits, labels)
            loss = loss / ACCUM_STEPS

        if scaler is not None:
            scaler.scale(loss).backward()
            if (step + 1) % ACCUM_STEPS == 0 or (step + 1) == len(loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        else:
            loss.backward()
            if (step + 1) % ACCUM_STEPS == 0 or (step + 1) == len(loader):
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * ACCUM_STEPS * images.size(0)
        n += images.size(0)
    return total_loss / max(n, 1)


# ═══════════════════════════════════════════════════════════════════════
#  Evaluation  (standard + TTA)
# ═══════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    """Standard evaluation (no TTA) — used for early stopping."""
    model.eval()
    total_loss = 0.0
    all_probs, all_labels, all_embs, all_pids = [], [], [], []
    n = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels_t = batch["label"].to(device, non_blocking=True)

        with autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits, embs = model(images)
        logits = logits.squeeze(-1)
        loss   = loss_fn(logits, labels_t)
        probs  = torch.sigmoid(logits)

        total_loss += loss.item() * images.size(0)
        n += images.size(0)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(batch["label"].numpy())
        all_embs.append(embs.cpu().numpy())
        all_pids.extend(batch["patient_id"])

    return (
        total_loss / max(n, 1),
        np.concatenate(all_probs).ravel(),
        np.concatenate(all_labels).ravel(),
        np.concatenate(all_embs),
        all_pids,
    )


@torch.no_grad()
def evaluate_tta(model, loader, device, n_aug=TTA_FLIPS):
    """
    Test-Time Augmentation: average predictions over 2^3 = 8 flip
    combinations (D, H, W axes).
    """
    model.eval()
    all_probs, all_labels, all_pids = [], [], []

    for batch in loader:
        img = batch["image"].to(device, non_blocking=True)
        lbl = batch["label"]

        tta_probs = []
        for flip_mask in range(n_aug):
            aug = img
            if flip_mask & 1:  aug = torch.flip(aug, [2])   # D
            if flip_mask & 2:  aug = torch.flip(aug, [3])   # H
            if flip_mask & 4:  aug = torch.flip(aug, [4])   # W
            with autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits, _ = model(aug)
            tta_probs.append(torch.sigmoid(logits.squeeze(-1)))

        avg_prob = torch.stack(tta_probs).mean(dim=0)
        all_probs.append(avg_prob.cpu().numpy())
        all_labels.append(lbl.numpy())
        all_pids.extend(batch["patient_id"])

    return (
        np.concatenate(all_probs).ravel(),
        np.concatenate(all_labels).ravel(),
        all_pids,
    )


# ═══════════════════════════════════════════════════════════════════════
#  Statistics
# ═══════════════════════════════════════════════════════════════════════

def bootstrap_auc(labels, probs, n_boot=2000):
    aucs = []
    rng  = np.random.default_rng(42)
    n    = len(labels)
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        if len(np.unique(labels[idx])) < 2:
            continue
        aucs.append(roc_auc_score(labels[idx], probs[idx]))
    aucs = np.array(aucs)
    return np.mean(aucs), np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)


def permutation_test(labels, probs, n_perm=1000):
    true_auc = roc_auc_score(labels, probs)
    rng   = np.random.default_rng(42)
    count = 0
    valid = 0
    for _ in range(n_perm):
        perm = rng.permutation(labels)
        if len(np.unique(perm)) < 2:
            continue
        valid += 1
        if roc_auc_score(perm, probs) >= true_auc:
            count += 1
    return count / max(valid, 1)


# ═══════════════════════════════════════════════════════════════════════
#  Per-fold training
# ═══════════════════════════════════════════════════════════════════════

def train_fold(
    train_ids: List[str],
    val_ids: List[str],
    labels: Dict[str, int],
    cfg,
    fold_idx: int,
) -> Dict:
    """
    Train one outer fold with:
      BalancedSampler + Focal(γ=2,α=1) + Mixup + GradAccum + TTA
    """
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    # ── Fold statistics from FULL outer-train set ───────────────────
    print(f"\n  Computing fold statistics from "
          f"{len(train_ids)} train patients ...")
    fold_stats = compute_fold_stats(train_ids, cfg)

    # ── Datasets ────────────────────────────────────────────────────
    train_ds = PKMapDataset(train_ids, labels, cfg,
                            fold_stats, augment=True)
    val_ds   = PKMapDataset(val_ids, labels, cfg,
                            fold_stats, augment=False)

    # ── Balanced sampling ───────────────────────────────────────────
    train_labels_arr = np.array([labels[pid] for pid in train_ids])
    sampler = BalancedSampler(train_labels_arr)
    n_pos = int(train_labels_arr.sum())
    n_neg = int((1 - train_labels_arr).sum())
    print(f"  Train: {len(train_ids)} "
          f"(pCR+={n_pos}, pCR-={n_neg})")
    print(f"  BalancedSampler: {len(sampler)} idx/epoch "
          f"({sampler.n_per_class} per class)")

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, sampler=sampler,
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory, drop_last=True,
        collate_fn=pad_collate_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
        collate_fn=pad_collate_fn,
    )

    # ── Model ───────────────────────────────────────────────────────
    model = build_model(cfg)

    # ── Focal Loss — no α re-weighting since BalancedSampler handles balance
    loss_fn = ClassBalancedFocalLoss(
        n_pos, n_neg,
        gamma=2.0, beta=CB_BETA,
        label_smoothing=LABEL_SMOOTH,
        use_class_weight=False,
    )
    print(f"  Loss: ClassBalancedFocalLoss (γ=2, β={CB_BETA}, no α weighting)")

    # ── Optimizer + scheduler ───────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0,
                      total_iters=WARMUP_EPOCHS)
    cosine = CosineAnnealingLR(optimizer, T_max=cfg.epochs - WARMUP_EPOCHS,
                                eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine],
                              milestones=[WARMUP_EPOCHS])

    scaler = GradScaler() if device.type == "cuda" else None

    # ── Training loop ───────────────────────────────────────────────
    fold_dir = cfg.output_dir / f"fold_{fold_idx}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    best_auc = 0.0
    best_epoch = 0
    patience_counter = 0
    best_state = None

    train_loader_noaug = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
        collate_fn=pad_collate_fn,
    )

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, loss_fn, optimizer, device, scaler, use_mixup=True)
        scheduler.step()

        val_loss, val_probs, val_labels_arr, _, _ = evaluate(
            model, val_loader, loss_fn, device)

        if len(np.unique(val_labels_arr)) < 2:
            print(f"  Epoch {epoch}: only one class in val set, skipping AUC")
            continue

        epoch_auc = roc_auc_score(val_labels_arr, val_probs)

        dt = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]
        print(f"  Epoch {epoch}/{cfg.epochs}: "
              f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"val_AUC={epoch_auc:.4f}  lr={lr_now:.2e}  ({dt:.1f}s)")

        # ── Early stopping / checkpoint ──────────────────────────────
        if epoch_auc > best_auc:
            best_auc = epoch_auc
            best_epoch = epoch
            patience_counter = 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, fold_dir / "best_model.pt")
            print(f"  ★ New best AUC: {best_auc:.4f} (epoch {epoch})")
        else:
            patience_counter += 1
            if patience_counter >= cfg.patience:
                print(f"  Early stop at epoch {epoch} "
                      f"(no improvement for {cfg.patience} epochs)")
                break

    # ── Load best and evaluate on full outer-val ─────────────────────
    model.load_state_dict(best_state)
    print(f"\n  Best model: epoch {best_epoch}, AUC={best_auc:.4f}")

    _, val_probs, val_labels_arr, val_embs, val_pids = evaluate(
        model, val_loader, loss_fn, device)
    std_auc = roc_auc_score(val_labels_arr, val_probs)

    tta_probs, _, _ = evaluate_tta(model, val_loader, device, n_aug=TTA_FLIPS)
    tta_auc = roc_auc_score(val_labels_arr, tta_probs)

    print(f"  Outer-val AUC (std): {std_auc:.4f}")
    print(f"  Outer-val AUC (TTA): {tta_auc:.4f}")

    # ── Train embeddings for analysis ─────────────────────────────────
    _, train_probs, train_labels_arr, train_embs, train_pids = evaluate(
        model, train_loader_noaug, loss_fn, device)

    # ── Save fold artifacts ───────────────────────────────────────────
    fold_results = {
        "fold":               fold_idx,
        "best_epoch":         best_epoch,
        "best_val_auc":       best_auc,
        "outer_val_auc_std":  std_auc,
        "outer_val_auc_tta":  tta_auc,
        "train_ids":          train_pids,
        "val_ids":            val_pids,
        "val_probs_std":      val_probs.tolist(),
        "val_probs_tta":      tta_probs.tolist(),
        "val_labels":         val_labels_arr.tolist(),
    }
    with open(fold_dir / "fold_results.json", "w") as f:
        json.dump(fold_results, f, indent=2)

    np.savez(
        fold_dir / "embeddings.npz",
        train_embs=train_embs, train_labels=train_labels_arr,
        train_pids=train_pids,
        val_embs=val_embs, val_labels=val_labels_arr,
        val_pids=val_pids,
    )
    torch.save(fold_stats, fold_dir / "fold_stats.pt")

    print(f"\n  Fold {fold_idx} complete: best_epoch={best_epoch}, "
          f"outer_AUC std={std_auc:.4f}  TTA={tta_auc:.4f}")
    return fold_results


# ═══════════════════════════════════════════════════════════════════════
#  Main: Stratified 5-fold CV
# ═══════════════════════════════════════════════════════════════════════

def run_stratified_cv(cfg):
    """Run full stratified 5-fold CV with all improvements."""
    profile = load_training_profile(__file__)
    apply_profile_to_cfg(cfg, profile)

    global ACCUM_STEPS, WARMUP_EPOCHS
    ACCUM_STEPS = int(getattr(cfg, "ACCUM_STEPS", ACCUM_STEPS))
    WARMUP_EPOCHS = int(getattr(cfg, "WARMUP_EPOCHS", WARMUP_EPOCHS))

    print(f"  Unified training profile: {profile.get('_profile_path')}")

    set_seed(cfg.seed)

    # ── Labels ────────────────────────────────────────────────────────
    labels = load_clinical_labels(cfg)
    if not labels:
        raise ValueError(
            f"No pCR labels found. Create {cfg.clinical_csv} with "
            "columns: patient_id,pCR")

    # ── Cohort ────────────────────────────────────────────────────────
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cohort_path = cfg.output_dir / "locked_cohort.txt"
    if not cohort_path.exists():
        cohort_path.write_text("\n".join(sorted(labels.keys())) + "\n")
        print(f"  [auto] locked_cohort.txt created: {len(labels)} patients")

    cohort = [l.strip() for l in open(cohort_path) if l.strip()]
    cohort_with_labels = [pid for pid in cohort if pid in labels]

    patient_ids    = np.array(cohort_with_labels)
    patient_labels = np.array([labels[pid] for pid in cohort_with_labels])
    n_pos = int(np.sum(patient_labels == 1))
    n_neg = int(np.sum(patient_labels == 0))

    _model_name = DenseNet121Classifier.__name__
    print(f"\n{'='*80}")
    print(f"  {_model_name}: CLASS-BALANCED TRAINING")
    print(f"{'='*80}")
    print(f"  Config source:   {type(cfg).__name__}")
    print(f"  Cohort:          {len(patient_ids)} patients  "
          f"(pCR+={n_pos}, pCR-={n_neg})")
    print(f"  Imbalance ratio: {n_neg / max(n_pos, 1):.2f}:1")
    print(f"  Input:           full min-crop at {cfg.target_spacing} mm iso (pad_collate_fn per batch)")
    print(f"  Spacing:         {cfg.target_spacing} mm iso")
    print(f"  Improvements:    BalancedSampler + CB-Focal [Cui 2019] "
          f"+ Mixup + GradAccum x{ACCUM_STEPS} + TTA x{TTA_FLIPS}")
    print(f"  Effective BS:    {cfg.batch_size} x {ACCUM_STEPS} = "
          f"{cfg.batch_size * ACCUM_STEPS}")

    # ── Outer folds ───────────────────────────────────────────────────
    skf = StratifiedKFold(
        n_splits=cfg.outer_folds, shuffle=True, random_state=cfg.seed)

    all_results       = []
    all_oof_probs_std = np.zeros(len(patient_ids))
    all_oof_probs_tta = np.zeros(len(patient_ids))
    all_oof_labels    = np.zeros(len(patient_ids))

    for fold_idx, (train_idx, val_idx) in enumerate(
        skf.split(patient_ids, patient_labels)
    ):
        train_ids = patient_ids[train_idx].tolist()
        val_ids   = patient_ids[val_idx].tolist()

        print(f"\n{'='*80}")
        print(f"  FOLD {fold_idx + 1}/{cfg.outer_folds}  "
              f"(train={len(train_ids)}, val={len(val_ids)})")
        print(f"{'='*80}")

        fold_result = train_fold(
            train_ids, val_ids, labels, cfg, fold_idx + 1)
        all_results.append(fold_result)

        # Collect OOF predictions
        all_oof_probs_std[val_idx] = np.array(fold_result["val_probs_std"])
        all_oof_probs_tta[val_idx] = np.array(fold_result["val_probs_tta"])
        all_oof_labels[val_idx]    = np.array(fold_result["val_labels"])

    # ── Aggregate results ─────────────────────────────────────────────
    print(f"\n{'='*80}")
    print(f"  CROSS-VALIDATION RESULTS  ({_model_name} — Class-Balanced)")
    print(f"{'='*80}")

    std_aucs = [r["outer_val_auc_std"] for r in all_results]
    tta_aucs = [r["outer_val_auc_tta"] for r in all_results]

    for r in all_results:
        print(f"  Fold {r['fold']}: best_val={r['best_val_auc']:.4f}  "
              f"outer_std={r['outer_val_auc_std']:.4f}  "
              f"outer_tta={r['outer_val_auc_tta']:.4f}")

    print(f"\n  Mean AUC (std): {np.mean(std_aucs):.4f} "
          f"± {np.std(std_aucs):.4f}")
    print(f"  Mean AUC (TTA): {np.mean(tta_aucs):.4f} "
          f"± {np.std(tta_aucs):.4f}")

    oof_auc_std = roc_auc_score(all_oof_labels, all_oof_probs_std)
    oof_auc_tta = roc_auc_score(all_oof_labels, all_oof_probs_tta)
    _, lo_tta, hi_tta = bootstrap_auc(all_oof_labels, all_oof_probs_tta)
    p_val = permutation_test(all_oof_labels, all_oof_probs_tta)

    print(f"\n  OOF AUC (std): {oof_auc_std:.4f}")
    print(f"  OOF AUC (TTA): {oof_auc_tta:.4f}")
    print(f"  Bootstrap 95% CI: [{lo_tta:.4f}, {hi_tta:.4f}]")
    print(f"  Permutation p-value: {p_val:.4f}")

    # ── Save ───────────────────────────────────────────────────────────
    summary = {
        "timestamp":    datetime.now().isoformat(),
        "model":        _model_name + "_ClassBalanced",
        "strategy":     ("BalancedSampler + CB-Focal [Cui 2019] + "
                         "Mixup [Zhang 2018] + GradAccum + TTA"),
        "n_samples":    len(patient_ids),
        "n_pcr_pos":    n_pos,
        "n_pcr_neg":    n_neg,
        "n_folds":      cfg.outer_folds,
        "fold_results": all_results,
        "mean_auc_std": float(np.mean(std_aucs)),
        "std_auc_std":  float(np.std(std_aucs)),
        "mean_auc_tta": float(np.mean(tta_aucs)),
        "std_auc_tta":  float(np.std(tta_aucs)),
        "oof_auc_std":  float(oof_auc_std),
        "oof_auc_tta":  float(oof_auc_tta),
        "bootstrap_ci_95": [float(lo_tta), float(hi_tta)],
        "permutation_p":   float(p_val),
        "improvements": [
            "BalancedSampler: minority oversampling",
            "ClassBalancedFocalLoss: effective number weighting (Cui 2019)",
            "Mixup: a=0.4 (Zhang 2018)",
            f"Gradient accumulation: effective BS={cfg.batch_size * ACCUM_STEPS}",
            "Gradient clipping: max_norm=1.0",
            f"Test-Time Augmentation: {TTA_FLIPS}x flip ensemble",
            f"LR schedule: {WARMUP_EPOCHS}-epoch warmup + cosine",
            f"Label smoothing: eps={LABEL_SMOOTH}",
        ],
        "resampling": {
            "target_spacing": list(cfg.target_spacing),
            "input":          "full min-crop (no crop/resize), padded per batch",
        },
        "config": {
            "batch_size":           cfg.batch_size,
            "effective_batch_size": cfg.batch_size * ACCUM_STEPS,
            "learning_rate":        cfg.learning_rate,
            "weight_decay":         cfg.weight_decay,
            "epochs":               cfg.epochs,
            "patience":             cfg.patience,
            "dropout":              cfg.dropout,
            "mixup_alpha":          MIXUP_ALPHA,
            "focal_gamma":          2.0,
            "cb_beta":              CB_BETA,
            "label_smoothing":      LABEL_SMOOTH,
        },
    }

    agg_path = cfg.output_dir / "densenet121_results.json"
    with open(agg_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Results saved to {agg_path}")

    oof_path = cfg.output_dir / "oof_predictions.json"
    oof_data = {}
    for i, pid in enumerate(patient_ids):
        oof_data[pid] = {
            "label":    int(all_oof_labels[i]),
            "prob_std": float(all_oof_probs_std[i]),
            "prob_tta": float(all_oof_probs_tta[i]),
        }
    with open(oof_path, "w") as f:
        json.dump(oof_data, f, indent=2)
    print(f"  OOF predictions saved to {oof_path}")
    print(f"\n  {_model_name} TRAINING COMPLETE")

    return all_results


if __name__ == "__main__":
    cfg = Config()
    results = run_stratified_cv(cfg)
