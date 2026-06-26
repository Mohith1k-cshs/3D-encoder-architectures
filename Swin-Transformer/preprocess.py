"""
preprocess.py — One-time DCE NIfTI → .pt conversion for the Swin-pCR pipeline.

Produces one .pt file per patient in CFG.PREPROCESS_DIR:

  image      : (4, D, H, W) float32  — Ch0=S_pre, Ch1=S_early, Ch2=S_late, Ch3=FTV mask
  seg_mask   : (D, H, W)   float32  — anatomical tumor mask (binary 0/1)
  tumor_mask : (D, H, W)   float32  — FTV mask (PE% ≥ CFG.FTV_THRESHOLD ∩ anatomical)
  label      : int  (0 = non-pCR, 1 = pCR)
  pid        : str

Run once before train_v2.py:
    python preprocess.py

Docker volume mounts assumed:
  ~/Projects/3d-encoders           -> /workspace/pipeline
  ~/Projects/ViT_BreastDCEDL       -> /data
"""

import os
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import nibabel as nib
import torch
import torch.nn.functional as F

from config import CFG


# ─────────────────────────────────────────────────────────────────
#  NIfTI helpers
# ─────────────────────────────────────────────────────────────────

def _nii_canonical(path: Path) -> Tuple[torch.Tensor, Tuple[float, float, float]]:
    """Load NIfTI, reorient to RAS+, move depth axis to position 0.
    Returns (arr, spacing) where spacing = (vz, vy, vx) mm/voxel.
    """
    vol     = nib.load(str(path))
    vol_ras = nib.as_closest_canonical(vol)
    arr     = torch.from_numpy(np.ascontiguousarray(vol_ras.get_fdata(dtype=np.float32)))
    zooms   = list(vol_ras.header.get_zooms()[:3])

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

    DCE channels use trilinear; binary masks use nearest-neighbour.
    """
    vz, vy, vx = spacing
    tz, ty, tx = target_spacing
    sz, sy, sx = vol.shape

    new_sz = max(1, round(sz * vz / tz))
    new_sy = max(1, round(sy * vy / ty))
    new_sx = max(1, round(sx * vx / tx))

    vol5d = vol.unsqueeze(0).unsqueeze(0).float()
    if is_mask:
        out = F.interpolate(vol5d, size=(new_sz, new_sy, new_sx), mode="nearest")
    else:
        out = F.interpolate(
            vol5d, size=(new_sz, new_sy, new_sx),
            mode="trilinear", align_corners=False,
        )
    return out.squeeze(0).squeeze(0)   # (Z', Y', X')


def _crop_roi_centered(
    img: torch.Tensor,
    mask: torch.Tensor,
    roi_size: Tuple[int, int, int],
) -> torch.Tensor:
    """Crop (C, Z, Y, X) to roi_size centered on tumor mask center of mass.

    Zero-pads if the crop window extends outside the volume.
    """
    rz, ry, rx = roi_size
    _, Z, Y, X = img.shape

    coords = torch.nonzero(mask, as_tuple=False)
    if coords.numel() == 0:
        cz, cy, cx = Z // 2, Y // 2, X // 2
    else:
        cz = int(coords[:, 0].float().mean().round())
        cy = int(coords[:, 1].float().mean().round())
        cx = int(coords[:, 2].float().mean().round())

    def _window(center, size, dim):
        start  = center - size // 2
        end    = start + size
        pad_lo = max(0, -start)
        pad_hi = max(0, end - dim)
        return max(0, start), min(dim, end), pad_lo, pad_hi

    z0, z1, pz0, pz1 = _window(cz, rz, Z)
    y0, y1, py0, py1 = _window(cy, ry, Y)
    x0, x1, px0, px1 = _window(cx, rx, X)

    cropped = img[:, z0:z1, y0:y1, x0:x1]
    if any([pz0, pz1, py0, py1, px0, px1]):
        cropped = F.pad(cropped, (px0, px1, py0, py1, pz0, pz1))
    return cropped   # (C, rz, ry, rx)


def _normalize_3ch(img: torch.Tensor) -> torch.Tensor:
    """
    Per-patient shared robust z-score across Ch0-Ch2.

    Foreground = non-zero pre-contrast voxels; shared clip/median/IQR
    computed from all three DCE channels pooled. Background zeroed.
    """
    fg = img[0] > 0.0
    all_vals = torch.cat([img[ch][fg] for ch in range(3)])
    if len(all_vals) == 0:
        return img

    lo  = torch.quantile(all_vals, 0.01)
    hi  = torch.quantile(all_vals, 0.99)

    clipped = torch.clamp(all_vals, lo.item(), hi.item())
    med = torch.median(clipped)
    q25 = torch.quantile(clipped, 0.25)
    q75 = torch.quantile(clipped, 0.75)
    iqr = (q75 - q25).clamp(min=1e-8)

    for ch in range(3):
        img[ch] = (torch.clamp(img[ch], lo.item(), hi.item()) - med) / iqr
        img[ch][~fg] = 0.0

    return img


# ─────────────────────────────────────────────────────────────────
#  Path helpers
# ─────────────────────────────────────────────────────────────────

def _dce_path(data_root: Path, pid: str, dataset: str, time_idx: int) -> Path:
    return data_root / "dce" / f"{pid}_{dataset}_vis1_dce_aqc_{time_idx}.nii.gz"


def _mask_path(data_root: Path, pid: str, dataset: str) -> Path:
    return data_root / "mask" / f"{pid}_{dataset}_vis1_mask.nii.gz"


# ─────────────────────────────────────────────────────────────────
#  Per-patient processing
# ─────────────────────────────────────────────────────────────────

def process_patient(
    pid: str,
    row: pd.Series,
    data_root: Path,
    dataset: str,
    roi_size: Tuple[int, int, int],
    ftv_threshold: float,
    target_spacing: Tuple[float, float, float],
) -> dict:
    """
    Load one patient's NIfTI files and return the .pt-ready dict.

    Pipeline:
      load → RAS+ reorient → resample to target_spacing →
      FTV mask → tumor-centered ROI crop → normalize → Ch3 FTV concat
    """
    pre_idx   = int(row["pre"])
    early_idx = int(row["post_early"])
    late_idx  = int(row["post_late"])

    s_pre,   sp   = _nii_canonical(_dce_path(data_root, pid, dataset, pre_idx))
    s_early, _    = _nii_canonical(_dce_path(data_root, pid, dataset, early_idx))
    s_late,  _    = _nii_canonical(_dce_path(data_root, pid, dataset, late_idx))
    mask,    sp_m = _nii_canonical(_mask_path(data_root, pid, dataset))
    mask = mask > 0.5

    # Resample to target spacing (1mm isotropic)
    s_pre   = _resample_to_1mm(s_pre,        sp,   target_spacing, is_mask=False)
    s_early = _resample_to_1mm(s_early,       sp,   target_spacing, is_mask=False)
    s_late  = _resample_to_1mm(s_late,        sp,   target_spacing, is_mask=False)
    mask    = _resample_to_1mm(mask.float(),  sp_m, target_spacing, is_mask=True)
    mask    = mask > 0.5

    # FTV mask: anatomical ∩ PE% ≥ threshold
    eps    = 1.0
    pe_pct = (s_early - s_pre) / s_pre.clamp(min=eps) * 100.0
    ftv    = mask & (pe_pct >= ftv_threshold)
    if ftv.sum() == 0:
        ftv = mask

    # Stack all channels for joint crop (keeps spatial alignment)
    stacked = torch.cat([
        torch.stack([s_pre, s_early, s_late], dim=0),  # (3, Z, Y, X)
        mask.float().unsqueeze(0),                       # (1, Z, Y, X)
        ftv.float().unsqueeze(0),                        # (1, Z, Y, X)
    ], dim=0)   # (5, Z, Y, X)

    stacked = _crop_roi_centered(stacked, mask, roi_size)
    stacked[3] = (stacked[3] > 0.5).float()   # re-binarize seg after padding
    stacked[4] = (stacked[4] > 0.5).float()   # re-binarize ftv after padding

    img   = stacked[:3]    # (3, Z, Y, X)
    seg   = stacked[3]     # (Z, Y, X)
    ftv_f = stacked[4]     # (Z, Y, X)

    # Normalise DCE channels only
    img = _normalize_3ch(img)

    # Concatenate FTV mask as Ch3
    img = torch.cat([img, ftv_f.unsqueeze(0)], dim=0)   # (4, Z, Y, X)

    assert not torch.isnan(img).any(), f"NaN in image for {pid}"
    assert not torch.isinf(img).any(), f"Inf in image for {pid}"

    return {
        "image":      img,          # (4, Z, Y, X) float32  Ch3=FTV mask
        "seg_mask":   seg,          # (Z, Y, X)   float32  anatomical mask
        "tumor_mask": ftv_f,        # (Z, Y, X)   float32  FTV mask
        "label":      int(row["pCR"]),
        "pid":        pid,
    }


# ─────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────

def main():
    data_root      = Path(CFG.DATA_ROOT)
    meta_csv       = Path(CFG.METADATA_CSV)
    out_dir        = Path(CFG.PREPROCESS_DIR)
    dataset        = CFG.DATASET
    roi_size       = CFG.ROI_SIZE
    ftv_thr        = CFG.FTV_THRESHOLD
    target_spacing = CFG.TARGET_SPACING

    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(meta_csv)
    df["pid"] = df["pid"].astype(str)
    df = df[df["dataset"] == dataset].copy()
    print(f"Metadata rows for {dataset.upper()}: {len(df)}")

    dce_dir  = data_root / "dce"
    mask_dir = data_root / "mask"

    ok, skipped = 0, 0
    for _, row in df.iterrows():
        pid      = str(row["pid"])
        out_path = out_dir / f"{pid}.pt"

        if out_path.exists():
            print(f"  SKIP {pid} (already exists)")
            ok += 1
            continue

        pre_file  = dce_dir  / f"{pid}_{dataset}_vis1_dce_aqc_{int(row['pre'])}.nii.gz"
        mask_file = mask_dir / f"{pid}_{dataset}_vis1_mask.nii.gz"

        if not pre_file.exists() or not mask_file.exists():
            print(f"  MISS {pid} — NIfTI file(s) not found, skipping")
            skipped += 1
            continue

        try:
            data = process_patient(
                pid, row, data_root, dataset, roi_size, ftv_thr, target_spacing,
            )
            torch.save(data, out_path)
            label_str = "pCR+" if data["label"] == 1 else "pCR-"
            print(f"  OK   {pid}  {label_str}  image={tuple(data['image'].shape)}")
            ok += 1
        except Exception as exc:
            print(f"  ERR  {pid} — {exc}")
            skipped += 1

    print(f"\nDone.  Saved: {ok}  Skipped/errors: {skipped}")
    print(f"Output dir: {out_dir}")


if __name__ == "__main__":
    main()
