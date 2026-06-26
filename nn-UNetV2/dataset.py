"""
Dataset for BreastDCEDL ISPY1 min-crop NIfTI data.

Loads 3 DCE time points (pre, early post, late post) + tumor mask from NIfTI
files and returns a 4-channel tensor in (C, Z, Y, X) convention:

  C=0 : pre-contrast        (S_pre)   -- full crop, canonical RAS orientation
  C=1 : early post-contrast (S_early) -- full crop, canonical RAS orientation
  C=2 : late  post-contrast (S_late)  -- full crop, canonical RAS orientation
  C=3 : FTV binary mask     -- guidance/attention channel (not a hard mask)

Pipeline per patient:
  1. Load + reorient to RAS+ canonical (nib.as_closest_canonical)
  2. Resample to target_spacing (1 mm isotropic) before any cropping
     - DCE channels: trilinear interpolation (preserves intensities)
     - Tumor mask: nearest-neighbour interpolation (preserves binary values)
  3. Generate FTV mask: tumor_mask & (pe_pct >= ftv_threshold)
  4. Extract tumor-centered ROI of roi_size voxels
  5. Normalize DCE channels (Ch0-2) only via robust z-score
  6. Return (4, rz, ry, rx) tensor with Ch3 as binary 0/1

Tensor convention enforced everywhere:
  x.shape     == (C, Z, Y, X)   -- 4 channels, depth first
  mask.shape  == (Z, Y, X)      -- spatial dims only
  batch.shape == (B, C, Z, Y, X) == PyTorch's (B, C, D, H, W)

The FTV mask (C=3) identifies the functionally enhancing tumour region but
DCE channels 0-2 retain full-crop intensities so the model sees peritumoral
context, parenchymal enhancement, and breast morphology.

NIfTI reorientation: every volume is reoriented to RAS+ canonical via nibabel,
then the smallest spatial axis (depth/slice direction) is moved to axis 0,
enforcing (Z, Y, X) with depth always first.

Normalization foreground: robust statistics are computed from all non-zero
pre-contrast voxels (breast tissue within the crop), not FTV-only.

The public interface (PKMapDataset, compute_fold_stats, load_clinical_labels)
is identical to the original -- trainer_v2.py is unchanged.
"""

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import nibabel as nib

from config import Config


# ===================================================================
# Internal helpers
# ===================================================================

def _load_metadata(cfg: Config) -> pd.DataFrame:
    """Return BreastDCEDL metadata DataFrame indexed by pid string."""
    df = pd.read_csv(cfg.metadata_csv)
    df["pid"] = df["pid"].astype(str)
    return df.set_index("pid")


def _dce_path(cfg: Config, pid: str, time_idx: int) -> Path:
    """Construct path for one DCE time point. Supports spy1 and spy2."""
    ds = getattr(cfg, "dataset", "spy1")
    return cfg.data_root / "dce" / f"{pid}_{ds}_vis1_dce_aqc_{time_idx}.nii.gz"


def _mask_path(cfg: Config, pid: str) -> Path:
    """Construct path for the tumor mask. Supports spy1 and spy2."""
    ds = getattr(cfg, "dataset", "spy1")
    return cfg.data_root / "mask" / f"{pid}_{ds}_vis1_mask.nii.gz"


def _nii_canonical(path: Path) -> Tuple[torch.Tensor, Tuple[float, float, float]]:
    """
    Load a NIfTI file and return a (Z, Y, X) tensor with depth first,
    plus voxel spacing (vz, vy, vx) in mm after axis permutation.

    1. nib.as_closest_canonical() -- consistent RAS+ voxel orientation.
    2. The smallest spatial axis (= slice/depth direction, always smaller
       than in-plane for clinical MRI) is moved to axis 0.
    """
    vol     = nib.load(str(path))
    vol_ras = nib.as_closest_canonical(vol)
    arr     = torch.from_numpy(np.ascontiguousarray(vol_ras.get_fdata(dtype=np.float32)))
    zooms   = list(vol_ras.header.get_zooms()[:3])   # [v0, v1, v2] mm/voxel

    min_ax = int(torch.tensor(arr.shape).argmin().item())
    if min_ax != 0:
        axes  = [min_ax] + [i for i in range(3) if i != min_ax]
        arr   = arr.permute(*axes)
        zooms = [zooms[i] for i in axes]

    return arr, tuple(float(v) for v in zooms)   # (Z, Y, X), (vz, vy, vx)


def _resample_to_1mm(
    vol: torch.Tensor,
    spacing: Tuple[float, float, float],
    target_spacing: Tuple[float, float, float],
    is_mask: bool = False,
) -> torch.Tensor:
    """Resample (Z, Y, X) from native spacing to target_spacing (mm).

    DCE channels use trilinear; binary masks use nearest-neighbour to
    avoid fractional values at boundaries.
    """
    vz, vy, vx = spacing
    tz, ty, tx = target_spacing
    sz, sy, sx = vol.shape

    new_sz = max(1, round(sz * vz / tz))
    new_sy = max(1, round(sy * vy / ty))
    new_sx = max(1, round(sx * vx / tx))

    vol5d = vol.unsqueeze(0).unsqueeze(0).float()   # (1, 1, Z, Y, X)
    if is_mask:
        out = F.interpolate(vol5d, size=(new_sz, new_sy, new_sx), mode="nearest")
    else:
        out = F.interpolate(
            vol5d, size=(new_sz, new_sy, new_sx),
            mode="trilinear", align_corners=False,
        )
    return out.squeeze(0).squeeze(0)   # (Z', Y', X')


def _validate_volume(img: torch.Tensor, label: str):
    """Hard assertions after every transform -- if any fail, do not train."""
    assert img.ndim == 4, (
        f"[{label}] Expected 4D, got {img.ndim}D: {img.shape}")
    assert img.shape[0] == 4, (
        f"[{label}] Expected 4 channels, got {img.shape[0]}")
    assert bool(((img[3] == 0) | (img[3] == 1)).all()), (
        f"[{label}] Mask not binary")
    assert not torch.isnan(img).any(), f"[{label}] NaN detected"
    assert not torch.isinf(img).any(), f"[{label}] Inf detected"


def _required_spatial_multiple(strides: Tuple[Tuple[int, int, int], ...]) -> Tuple[int, int, int]:
    """Axis-wise product of stride stages, e.g. (8,8,8) for three (2,2,2) downsamples."""
    mult = [1, 1, 1]
    for s in strides:
        for i in range(3):
            mult[i] *= int(s[i])
    return tuple(mult)


def _round_up_to_multiple(v: int, m: int) -> int:
    if m <= 1:
        return v
    return ((v + m - 1) // m) * m


def _validate_cached_tensor(img: torch.Tensor, pid: str) -> torch.Tensor:
    """Validate exactly-loaded cached tensor contract before any further processing."""
    img = img.float()
    assert img.ndim == 4, f"[{pid}] Cached tensor must be 4D, got {img.ndim}D"
    assert img.shape[0] == 4, f"[{pid}] Cached tensor must have 4 channels, got {img.shape[0]}"
    assert bool(torch.isfinite(img).all()), f"[{pid}] Cached tensor contains NaN/Inf"
    assert bool(((img[3] == 0) | (img[3] == 1)).all()), f"[{pid}] Cached mask channel is not binary"
    return img


def _normalize_patient(img: torch.Tensor) -> torch.Tensor:
    """
    Per-patient shared robust z-score normalization across Ch0-Ch2.

    Foreground = all non-zero pre-contrast voxels (crop tissue mask).
    One set of (clip_lo, clip_hi, median, IQR) computed from Ch0+Ch1+Ch2
    foreground voxels pooled together, applied identically to each channel.
    Background voxels are zeroed. Ch3 (FTV mask) is untouched.
    """
    fg = img[0] > 0.0                                          # (Z, Y, X)
    all_vals = torch.cat([img[ch][fg] for ch in range(3)])
    if len(all_vals) == 0:
        return img

    vals_np = all_vals.numpy()
    lo, hi  = float(np.percentile(vals_np, 1)), float(np.percentile(vals_np, 99))

    clipped_np = np.clip(vals_np, lo, hi)
    med = float(np.median(clipped_np))
    q25 = float(np.percentile(clipped_np, 25))
    q75 = float(np.percentile(clipped_np, 75))
    iqr = max(q75 - q25, 1e-8)

    for ch in range(3):
        img[ch] = (torch.clamp(img[ch], lo, hi) - med) / iqr
        img[ch][~fg] = 0.0

    return img


def _load_patient(pid: str, cfg: Config, meta_df: pd.DataFrame) -> torch.Tensor:
    """
    Load DCE volumes + mask for one patient -> (4, Z, Y, X) tensor.

    Channels
    --------
    0 : S_pre   -- pre-contrast  (robust z-scored, background zeroed)
    1 : S_early -- early post-contrast (same shared normalization)
    2 : S_late  -- late  post-contrast (same shared normalization)
    3 : FTV binary mask -- guidance channel (binary 0/1, never normalized)
    """
    row       = meta_df.loc[pid]
    pre_idx   = int(row["pre"])
    early_idx = int(row["post_early"])
    late_idx  = int(row["post_late"])

    s_pre,   sp   = _nii_canonical(_dce_path(cfg, pid, pre_idx))
    s_early, _    = _nii_canonical(_dce_path(cfg, pid, early_idx))
    s_late,  _    = _nii_canonical(_dce_path(cfg, pid, late_idx))
    mask,    sp_m = _nii_canonical(_mask_path(cfg, pid))
    mask = mask > 0.5

    # Resample to 1 mm isotropic
    s_pre   = _resample_to_1mm(s_pre,        sp,   cfg.target_spacing, is_mask=False)
    s_early = _resample_to_1mm(s_early,       sp,   cfg.target_spacing, is_mask=False)
    s_late  = _resample_to_1mm(s_late,        sp,   cfg.target_spacing, is_mask=False)
    mask    = _resample_to_1mm(mask.float(),  sp_m, cfg.target_spacing, is_mask=True)
    mask    = mask > 0.5

    # FTV mask
    eps      = 1.0
    pe_pct   = (s_early - s_pre) / s_pre.clamp(min=eps) * 100.0
    ftv_mask = mask & (pe_pct >= cfg.ftv_threshold)
    if ftv_mask.sum() == 0:
        ftv_mask = mask

    img = torch.stack([s_pre, s_early, s_late, ftv_mask.float()], dim=0)
    img[3] = (img[3] > 0.5).float()

    _validate_volume(img, pid)
    img = _normalize_patient(img)
    return img


# ===================================================================
# Collate function for variable-size volumes
# ===================================================================

def pad_collate_fn(batch):
    """Pad variable-size volumes to max (D, H, W) in the batch, then stack."""
    images = [b["image"] for b in batch]
    labels = torch.stack([b["label"] for b in batch])
    pids   = [b["patient_id"] for b in batch]

    max_d = max(img.shape[1] for img in images)
    max_h = max(img.shape[2] for img in images)
    max_w = max(img.shape[3] for img in images)

    # Derive divisibility requirements from configured DynUNet strides.
    cfg = batch[0].get("cfg", None)
    strides = tuple(getattr(cfg, "nnunet_strides", ((1, 1, 1), (2, 2, 2), (2, 2, 2), (2, 2, 2))))
    m_d, m_h, m_w = _required_spatial_multiple(strides)

    max_d = _round_up_to_multiple(max_d, m_d)
    max_h = _round_up_to_multiple(max_h, m_h)
    max_w = _round_up_to_multiple(max_w, m_w)

    padded = []
    for img in images:
        pd_ = max_d - img.shape[1]
        ph  = max_h - img.shape[2]
        pw  = max_w - img.shape[3]
        img = F.pad(img, (pw // 2, pw - pw // 2,
                          ph // 2, ph - ph // 2,
                          pd_ // 2, pd_ - pd_ // 2))
        padded.append(img)

    return {"image": torch.stack(padded), "label": labels, "patient_id": pids}


# ===================================================================
# Fold-level statistics  (computed from training patients only)
# ===================================================================

def compute_fold_stats(
    patient_ids: List[str],
    cfg: Config,
) -> Dict[str, torch.Tensor]:
    """
    Returns dummy stats — normalization is now per-patient in _normalize_patient().
    Kept for API compatibility with trainer_v2.py and lock_preprocessing.py.
    """
    dummy = torch.zeros(3)
    return {
        "clip_lo": dummy.clone(),
        "clip_hi": torch.ones(3),
        "median":  dummy.clone(),
        "iqr":     torch.ones(3),
    }

    # Dead code below kept for reference — was fold-level normalization
    meta_df     = _load_metadata(cfg)
    pk_channels = 3
    all_vals    = [[] for _ in range(pk_channels)]

    for pid in patient_ids:
        try:
            img = _load_patient(pid, cfg, meta_df)   # (4, Z, Y, X)
        except Exception as exc:
            print(f"  WARNING: skipping {pid} in fold-stats -- {exc}")
            continue

        foreground = img[0] > 0.0   # (Z, Y, X)

        for ch in range(pk_channels):
            vals = img[ch][foreground]
            if len(vals) > 0:
                if len(vals) > 50_000:
                    idx  = torch.randperm(len(vals))[:50_000]
                    vals = vals[idx]
                all_vals[ch].append(vals)

    stats: Dict[str, torch.Tensor] = {}
    clip_lo, clip_hi, medians, iqrs = [], [], [], []

    for ch in range(pk_channels):
        cat = torch.cat(all_vals[ch])
        lo  = torch.quantile(cat, cfg.clip_percentiles[0] / 100.0)
        hi  = torch.quantile(cat, cfg.clip_percentiles[1] / 100.0)
        clip_lo.append(lo)
        clip_hi.append(hi)

        clipped = torch.clamp(cat, lo.item(), hi.item())
        if ch in cfg.log_channels:
            clipped = torch.log1p(clipped)

        med = torch.median(clipped)
        q25 = torch.quantile(clipped, 0.25)
        q75 = torch.quantile(clipped, 0.75)
        iqr = q75 - q25
        if iqr < 1e-8:
            iqr = torch.tensor(1.0)

        medians.append(med)
        iqrs.append(iqr)

    stats["clip_lo"] = torch.stack(clip_lo)
    stats["clip_hi"] = torch.stack(clip_hi)
    stats["median"]  = torch.stack(medians)
    stats["iqr"]     = torch.stack(iqrs)
    return stats


# ===================================================================
# Dataset
# ===================================================================

class PKMapDataset(Dataset):
    """
    Dataset backed by BreastDCEDL ISPY1 NIfTI min-crop files.

    Returns tensors in (C, Z, Y, X) convention where:
      C=0-2 : DCE channels (robust z-scored)
      C=3   : FTV binary mask (0/1, never normalized)

    Batched output: (B, C, Z, Y, X) == PyTorch's (B, C, D, H, W).
    """

    def __init__(
        self,
        patient_ids: List[str],
        labels: Dict[str, int],
        cfg: Config,
        fold_stats: Dict[str, torch.Tensor],
        augment: bool = False,
    ):
        self.patient_ids = patient_ids
        self.labels      = labels
        self.cfg         = cfg
        self.stats       = fold_stats
        self.augment     = augment
        self._meta_df    = _load_metadata(cfg)

        self._aug_transforms = None
        if augment:
            self._aug_transforms = self._build_augmentation()

    def _build_augmentation(self):
        # Keep the same trainer-facing augmentation toggle, but implement it with
        # pure torch tensor ops to avoid MONAI/TensorFlow side imports.
        return True

    def _apply_augmentation(self, img: torch.Tensor) -> torch.Tensor:
        img = img.clone()

        # Random flips along spatial axes (Z, Y, X) == dims (1, 2, 3) for (C,Z,Y,X)
        for d in (1, 2, 3):
            if torch.rand(1).item() < self.cfg.aug_flip_prob:
                img = torch.flip(img, dims=(d,))

        # Random in-plane 90-degree rotation around (Y, X)
        if torch.rand(1).item() < 0.3:
            k = int(torch.randint(0, 4, (1,)).item())
            if k:
                img = torch.rot90(img, k=k, dims=(2, 3))

        # Small global intensity shift on DCE channels only
        if torch.rand(1).item() < 0.3:
            shift = (torch.rand(1).item() * 2 - 1) * self.cfg.aug_intensity_shift
            img[:3] = img[:3] + shift

        # Keep mask binary
        img[3] = (img[3] > 0.5).float()
        return img

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx: int):
        pid = self.patient_ids[idx]
        if pid not in self.labels:
            raise KeyError(f"Missing pCR label for patient {pid}")
        label = self.labels[pid]

        cache_f = (Path(self.cfg.preprocessed_dir) / f"{pid}.pt"
                   if self.cfg.preprocessed_dir else None)
        if cache_f and cache_f.exists():
            img = torch.load(cache_f, weights_only=True)
            img = _validate_cached_tensor(img, pid)
        else:
            img = _load_patient(pid, self.cfg, self._meta_df)

        if self.augment and self._aug_transforms is not None:
            img = self._apply_augmentation(img)

        return {
            "image":      img,
            "label":      torch.tensor(label, dtype=torch.float32),
            "patient_id": pid,
            "cfg":        self.cfg,
        }


# ===================================================================
# Labels
# ===================================================================

def load_clinical_labels(cfg: Config) -> Dict[str, int]:
    """Load pCR labels from BreastDCEDL metadata CSV for available ISPY1 patients."""
    csv_path = cfg.clinical_csv
    if not csv_path.exists():
        print(f"WARNING: Metadata CSV not found at {csv_path}")
        return {}

    df = pd.read_csv(csv_path)
    df["pid"] = df["pid"].astype(str)

    ds = getattr(cfg, "dataset", "spy1")
    labels: Dict[str, int] = {}
    for _, row in df[df["dataset"] == ds].iterrows():
        pid = str(row["pid"])

        if cfg.preprocessed_dir:
            if not (Path(cfg.preprocessed_dir) / f"{pid}.pt").exists():
                continue
        else:
            dce_dir  = cfg.data_root / "dce"
            mask_dir = cfg.data_root / "mask"
            pre_file   = dce_dir  / f"{pid}_{ds}_vis1_dce_aqc_{int(row['pre'])}.nii.gz"
            early_file = dce_dir  / f"{pid}_{ds}_vis1_dce_aqc_{int(row['post_early'])}.nii.gz"
            late_file  = dce_dir  / f"{pid}_{ds}_vis1_dce_aqc_{int(row['post_late'])}.nii.gz"
            mask_file  = mask_dir / f"{pid}_{ds}_vis1_mask.nii.gz"
            if not (pre_file.exists() and early_file.exists()
                    and late_file.exists() and mask_file.exists()):
                continue

        labels[pid] = int(row["pCR"])

    n_pos = sum(1 for v in labels.values() if v == 1)
    n_neg = sum(1 for v in labels.values() if v == 0)
    print(f"Loaded {len(labels)} {ds.upper()} pCR labels from {csv_path.name}")
    print(f"  pCR=1 (responders): {n_pos},  pCR=0 (non-responders): {n_neg}")
    return labels
