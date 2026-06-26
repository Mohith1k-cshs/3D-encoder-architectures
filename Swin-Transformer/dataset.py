"""
Dataset and data-loading utilities for the Swin-pCR pipeline.

Reads preprocessed .pt files produced by preprocess.py, applies online
augmentation, and provides a balanced sampler for training.

Each .pt file contains:
  image      : (4, D, H, W) float32  — Ch0=S_pre, Ch1=S_early, Ch2=S_late, Ch3=FTV mask
  seg_mask   : (D, H, W)   float32  — anatomical tumor mask (binary)
  tumor_mask : (D, H, W)   float32  — FTV mask (PE% ≥ 70% ∩ anatomical)
  label      : int  (0 = non-pCR, 1 = pCR)
  pid        : str
"""
import os
import random
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler, DataLoader
import numpy as np

from config import CFG


# ═══════════════════════════════════════════════════════════════
#  Augmentations  (3D, applied on CPU before collate)
# ═══════════════════════════════════════════════════════════════

def random_flip3d(img, seg, tumor, p=0.5):
    """Random flip along each spatial axis independently."""
    for axis in (1, 2, 3):          # C,D,H,W  → flip D/H/W
        if random.random() < p:
            img = torch.flip(img, [axis])
            seg = torch.flip(seg, [axis - 1])
            tumor = torch.flip(tumor, [axis - 1])
    return img, seg, tumor


def random_rot90_3d(img, seg, tumor):
    """Random 0/90/180/270-deg rotation in the H-W plane (both 64, shape-preserving)."""
    k = random.randint(0, 3)
    if k > 0:
        img = torch.rot90(img, k, [2, 3])       # rotate H,W  (both 64 — equal)
        seg = torch.rot90(seg, k, [1, 2])
        tumor = torch.rot90(tumor, k, [1, 2])
    return img, seg, tumor


def random_intensity_shift(img, offset=0.05):
    """Random global intensity shift on DCE channels only (Ch0-2)."""
    delta = random.uniform(-offset, offset)
    img[:3] = img[:3] + delta
    return img


def _bbox_from_mask(mask, margin=10):
    """Return (dmin, dmax, hmin, hmax, wmin, wmax) from binary mask or None."""
    nz = torch.nonzero(mask > 0.5, as_tuple=False)
    if nz.numel() == 0:
        return None

    d = int(mask.shape[0])
    h = int(mask.shape[1])
    w = int(mask.shape[2])

    dmin = max(0, int(nz[:, 0].min()) - margin)
    dmax = min(d - 1, int(nz[:, 0].max()) + margin)
    hmin = max(0, int(nz[:, 1].min()) - margin)
    hmax = min(h - 1, int(nz[:, 1].max()) + margin)
    wmin = max(0, int(nz[:, 2].min()) - margin)
    wmax = min(w - 1, int(nz[:, 2].max()) + margin)
    return dmin, dmax, hmin, hmax, wmin, wmax


def _crop_resize_to_target(img, seg, tumor, target_size=(64, 64, 64), margin=10):
    """Tumor-centered crop + resize for memory-safe fixed-size Swin input."""
    bbox = _bbox_from_mask(tumor, margin=margin)

    if bbox is None:
        img_out = F.interpolate(
            img.unsqueeze(0), size=target_size, mode="trilinear", align_corners=False
        ).squeeze(0)
        seg_out = F.interpolate(
            seg.unsqueeze(0).unsqueeze(0), size=target_size, mode="nearest"
        ).squeeze(0).squeeze(0)
        tumor_out = F.interpolate(
            tumor.unsqueeze(0).unsqueeze(0), size=target_size, mode="nearest"
        ).squeeze(0).squeeze(0)
        return img_out, seg_out, tumor_out

    dmin, dmax, hmin, hmax, wmin, wmax = bbox
    img_crop = img[:, dmin:dmax + 1, hmin:hmax + 1, wmin:wmax + 1]
    seg_crop = seg[dmin:dmax + 1, hmin:hmax + 1, wmin:wmax + 1]
    tumor_crop = tumor[dmin:dmax + 1, hmin:hmax + 1, wmin:wmax + 1]

    img_out = F.interpolate(
        img_crop.unsqueeze(0), size=target_size, mode="trilinear", align_corners=False
    ).squeeze(0)
    seg_out = F.interpolate(
        seg_crop.unsqueeze(0).unsqueeze(0), size=target_size, mode="nearest"
    ).squeeze(0).squeeze(0)
    tumor_out = F.interpolate(
        tumor_crop.unsqueeze(0).unsqueeze(0), size=target_size, mode="nearest"
    ).squeeze(0).squeeze(0)
    return img_out, seg_out, tumor_out


def _aug_cfg():
    aug = getattr(CFG, "AUG", {})
    return {
        "flip_prob": float(aug.get("flip_prob", 0.5)),
        "rot90_prob": float(aug.get("rot90_prob", 0.3)),
        "affine_prob": float(aug.get("affine_prob", 0.3)),
        "affine_scale_range": float(aug.get("affine_scale_range", 0.1)),
        "intensity_shift_prob": float(aug.get("intensity_shift_prob", 0.3)),
        "intensity_shift_offset": float(aug.get("intensity_shift_offset", 0.05)),
    }


def _build_monai_aug(cfg_aug):
    from monai.transforms import Compose, RandFlipd, RandRotate90d, RandAffined

    s = cfg_aug["affine_scale_range"]
    return Compose([
        RandFlipd(keys=["image", "seg", "tumor"], prob=cfg_aug["flip_prob"], spatial_axis=0),
        RandFlipd(keys=["image", "seg", "tumor"], prob=cfg_aug["flip_prob"], spatial_axis=1),
        RandFlipd(keys=["image", "seg", "tumor"], prob=cfg_aug["flip_prob"], spatial_axis=2),
        RandRotate90d(keys=["image", "seg", "tumor"], prob=cfg_aug["rot90_prob"], max_k=3, spatial_axes=(1, 2)),
        RandAffined(
            keys=["image", "seg", "tumor"],
            prob=cfg_aug["affine_prob"],
            rotate_range=(0.0, 0.0, 0.0),
            scale_range=((s, s), (s, s), (s, s)),
            mode=["bilinear", "nearest", "nearest"],
            padding_mode="zeros",
        ),
    ])


_MONAI_AUG = None


def augment(img, seg, tumor):
    """Unified augmentation pipeline for training (same across architectures)."""
    global _MONAI_AUG
    cfg_aug = _aug_cfg()

    if _MONAI_AUG is None:
        _MONAI_AUG = _build_monai_aug(cfg_aug)

    sample = {
        "image": img,
        "seg": seg.unsqueeze(0),
        "tumor": tumor.unsqueeze(0),
    }
    sample = _MONAI_AUG(sample)

    img = sample["image"]
    seg = sample["seg"].squeeze(0)
    tumor = sample["tumor"].squeeze(0)

    if random.random() < cfg_aug["intensity_shift_prob"]:
        img = random_intensity_shift(img, offset=cfg_aug["intensity_shift_offset"])

    seg = (seg > 0.5).float()
    tumor = (tumor > 0.5).float()
    img[3] = (img[3] > 0.5).float()

    return img, seg, tumor


# ═══════════════════════════════════════════════════════════════
#  Dataset
# ═══════════════════════════════════════════════════════════════

class PCRDataset(Dataset):
    """
    Loads preprocessed .pt files (created by preprocess.py).

    image      : (4, D, H, W) float32  — Ch0=S_pre, Ch1=S_early, Ch2=S_late, Ch3=FTV mask
    seg_mask   : (D, H, W)   float32  — anatomical tumor mask
    tumor_mask : (D, H, W)   float32  — FTV mask
    label      : int  (0 or 1)
    pid        : str
    """
    def __init__(self, pt_paths, train=True, labels_by_pid=None):
        self.paths = pt_paths
        self.train = train
        self.labels_by_pid = labels_by_pid or {}

        # preload labels for balanced sampling
        self.labels = []
        self.pids = []
        for p in pt_paths:
            pid = Path(p).stem
            self.pids.append(pid)

            # Preferred source on HPC tensor-only caches: metadata label map.
            if pid in self.labels_by_pid:
                self.labels.append(int(self.labels_by_pid[pid]))
                continue

            # Fallback: legacy dict-style .pt with embedded label/pid.
            d = torch.load(p, map_location="cpu", weights_only=False)
            if isinstance(d, dict) and "label" in d:
                self.labels.append(int(d["label"]))
                # keep the authoritative pid if present
                if "pid" in d:
                    self.pids[-1] = str(d["pid"])
            else:
                raise ValueError(
                    f"No label available for {p}. "
                    "Provide labels_by_pid or use dict-style .pt with 'label'."
                )
        self.labels = np.array(self.labels)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        pid = Path(path).stem

        data = torch.load(self.paths[idx], map_location="cpu", weights_only=False)

        if isinstance(data, dict):
            # Legacy rich cache format
            img = data["image"].float()           # (4, D, H, W)
            seg = data.get("seg_mask", (img[3] > 0.5).float()).float()
            tumor = data.get("tumor_mask", seg).float()
            pid = str(data.get("pid", pid))
            label = int(data.get("label", self.labels_by_pid.get(pid)))
        elif torch.is_tensor(data):
            # HPC cache format: tensor-only (4, D, H, W)
            img = data.float()
            expected_ch = int(getattr(CFG, "IN_CHANNELS", 4))
            if img.ndim != 4 or img.shape[0] != expected_ch:
                raise ValueError(f"Unexpected tensor cache shape for {path}: {tuple(img.shape)}")
            seg = (img[3] > 0.5).float()
            tumor = seg.clone()
            if pid not in self.labels_by_pid:
                raise ValueError(
                    f"No metadata label found for tensor cache {path} (pid={pid})."
                )
            label = int(self.labels_by_pid[pid])
        else:
            raise TypeError(f"Unsupported .pt payload type for {path}: {type(data)}")

        use_full = bool(getattr(CFG, "SWIN_USE_FULL_VOLUME", True))
        if not use_full:
            target_size = tuple(getattr(CFG, "SWIN_INPUT_SIZE", (64, 64, 64)))
            margin = int(getattr(CFG, "SWIN_TUMOR_MARGIN", 10))
            img, seg, tumor = _crop_resize_to_target(
                img, seg, tumor, target_size=target_size, margin=margin
            )

        if self.train:
            img, seg, tumor = augment(img, seg, tumor)

        # Convert MONAI MetaTensor outputs to plain Tensor to reduce metadata overhead.
        img = torch.as_tensor(img, dtype=torch.float32).contiguous()
        seg = torch.as_tensor(seg, dtype=torch.float32).contiguous()
        tumor = torch.as_tensor(tumor, dtype=torch.float32).contiguous()
        seg = (seg > 0.5).float()
        tumor = (tumor > 0.5).float()
        img[3] = (img[3] > 0.5).float()

        return {
            "image": img,
            "seg_mask": seg,
            "tumor_mask": tumor,
            "label": torch.tensor(label, dtype=torch.float32),
            "pid": pid,
        }


# ═══════════════════════════════════════════════════════════════
#  Balanced Sampler
# ═══════════════════════════════════════════════════════════════

class BalancedSampler(Sampler):
    """
    Over-samples minority class so every epoch sees ~equal class counts.
    Each epoch yields len(majority_class)*2 indices.
    """
    def __init__(self, labels):
        self.labels = np.array(labels)
        self.pos_idx = np.where(self.labels == 1)[0]
        self.neg_idx = np.where(self.labels == 0)[0]
        n_per_class = max(len(self.pos_idx), len(self.neg_idx))
        self.n_per_class = n_per_class

    def __iter__(self):
        pos = np.random.choice(self.pos_idx, self.n_per_class, replace=True)
        neg = np.random.choice(self.neg_idx, self.n_per_class, replace=True)
        idx = np.concatenate([pos, neg])
        np.random.shuffle(idx)
        return iter(idx.tolist())

    def __len__(self):
        return 2 * self.n_per_class


# ═══════════════════════════════════════════════════════════════
#  DataLoader builder
# ═══════════════════════════════════════════════════════════════

def build_loaders(train_paths, val_paths, batch_size=None, labels_by_pid=None):
    bs = batch_size or CFG.BATCH_SIZE
    train_ds = PCRDataset(train_paths, train=True, labels_by_pid=labels_by_pid)
    val_ds   = PCRDataset(val_paths,   train=False, labels_by_pid=labels_by_pid)

    sampler = BalancedSampler(train_ds.labels)

    train_loader = DataLoader(
        train_ds, batch_size=bs, sampler=sampler,
        num_workers=0, pin_memory=True, drop_last=True,
        collate_fn=_pad_collate_variable_3d,
    )
    val_loader = DataLoader(
        val_ds, batch_size=bs, shuffle=False,
        num_workers=0, pin_memory=True, drop_last=False,
        collate_fn=_pad_collate_variable_3d,
    )
    return train_loader, val_loader


def _pad_collate_variable_3d(batch):
    """Pad variable-size (C,D,H,W) tensors to max (D,H,W) in-batch."""
    images = [b["image"] for b in batch]
    labels = torch.stack([b["label"] for b in batch])
    pids = [b["pid"] for b in batch]

    max_d = max(img.shape[1] for img in images)
    max_h = max(img.shape[2] for img in images)
    max_w = max(img.shape[3] for img in images)

    padded_images = []
    padded_seg = []
    padded_tumor = []

    for b in batch:
        img = b["image"]
        seg = b["seg_mask"]
        tumor = b["tumor_mask"]

        pd_ = max_d - img.shape[1]
        ph = max_h - img.shape[2]
        pw = max_w - img.shape[3]

        img = F.pad(
            img,
            (pw // 2, pw - pw // 2,
             ph // 2, ph - ph // 2,
             pd_ // 2, pd_ - pd_ // 2),
        )
        seg = F.pad(
            seg,
            (pw // 2, pw - pw // 2,
             ph // 2, ph - ph // 2,
             pd_ // 2, pd_ - pd_ // 2),
        )
        tumor = F.pad(
            tumor,
            (pw // 2, pw - pw // 2,
             ph // 2, ph - ph // 2,
             pd_ // 2, pd_ - pd_ // 2),
        )

        padded_images.append(img)
        padded_seg.append(seg)
        padded_tumor.append(tumor)

    return {
        "image": torch.stack(padded_images),
        "seg_mask": torch.stack(padded_seg),
        "tumor_mask": torch.stack(padded_tumor),
        "label": labels,
        "pid": pids,
    }
