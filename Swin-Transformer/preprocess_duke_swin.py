"""
preprocess_duke_swin.py — Duke NIfTI -> .pt conversion for the Swin-pCR pipeline.

Duke-specific loading:
  - DCE files: {pid}_duke_dce_aqc_{idx}.nii.gz in crop_min_dce/
  - Masks: MAMA-MIA full-volume segmentations — loaded raw (no canonical),
    axis-flipped, and cropped via original+min-crop metadata offsets
  - NO canonical reorientation — Duke DCE has identity affine

Pipeline:
  load raw → resample to target_spacing → FTV mask →
  tumor-centered ROI crop → normalize → Ch3 FTV concat

Produces one .pt file per patient in CFG.PREPROCESS_DIR:
  image      : (4, D, H, W) float32  — Ch0=S_pre, Ch1=S_early, Ch2=S_late, Ch3=FTV mask
  seg_mask   : (D, H, W)   float32  — MAMA-MIA tumor mask (binary 0/1)
  tumor_mask : (D, H, W)   float32  — FTV mask (PE% >= threshold AND tumor)
  label      : int  (0 = non-pCR, 1 = pCR)
  pid        : str

Run once before train_v2.py:
    python preprocess_duke_swin.py

Docker volume mounts assumed:
  ~/Projects/3d-encoders           -> /workspace
  ~/Projects/ViT_BreastDCEDL       -> /data
"""

from itertools import permutations
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import nibabel as nib
import torch
import torch.nn.functional as F

from config_swin_duke import CFG


# -----------------------------------------------------------------
#  Path helpers
# -----------------------------------------------------------------

def _dce_path(dce_dir: Path, pid: str, time_idx: int) -> Path:
    return dce_dir / f"{pid}_duke_dce_aqc_{time_idx}.nii.gz"


def _mask_path(mask_dir: Path, pid: str) -> Path:
    num = pid.replace("Breast_MRI_", "")
    return mask_dir / f"DUKE_{num}.nii.gz"


# -----------------------------------------------------------------
#  NIfTI helpers  (Duke: raw loading, no canonical)
# -----------------------------------------------------------------

def _load_dce_raw(path: Path) -> Tuple[torch.Tensor, Tuple[float, float, float]]:
    """Load Duke DCE NIfTI raw — identity affine, (Z, Y, X) as stored.
    Returns (arr, spacing) where spacing = (vz, vy, vx) mm/voxel.
    """
    vol   = nib.load(str(path))
    arr   = np.ascontiguousarray(vol.get_fdata(dtype=np.float32))
    zooms = tuple(float(v) for v in vol.header.get_zooms()[:3])
    return torch.from_numpy(arr), zooms


def _load_mama_mia_mask(
    mask_path: Path,
    row_min: pd.Series,
    row_org: pd.Series,
) -> torch.Tensor:
    """
    Align a MAMA-MIA full-volume mask to the Duke min-crop DCE voxel grid.

    The mask is stored as (n_xy, n_xy, n_z) with a signed affine.
    Axis 0 (i) and axis 2 (k) are reversed relative to the Duke DCE voxel
    convention — flip them before transposing to (z, row, col).
    """
    n_z  = int(float(row_min["n_z"]))
    n_xy = int(float(row_min["n_xy"]))

    org_mask_start = int(float(row_org["mask_start"]))
    org_sraw       = int(float(row_org["sraw"]))
    org_scol       = int(float(row_org["scol"]))
    org_n_z        = int(float(row_org["n_z"]))
    org_n_xy       = int(float(row_org["n_xy"]))

    crop_mask_start = int(float(row_min["mask_start"]))
    crop_sraw       = int(float(row_min["sraw"]))
    crop_scol       = int(float(row_min["scol"]))

    z_start   = org_mask_start - crop_mask_start
    row_start = org_sraw       - crop_sraw
    col_start = org_scol       - crop_scol

    mask_nii = nib.load(str(mask_path))
    mask_arr = mask_nii.get_fdata(dtype=np.float32)
    aff      = mask_nii.affine

    if aff[0, 0] < 0:
        mask_arr = mask_arr[::-1, :, :]
    if aff[2, 2] < 0:
        mask_arr = mask_arr[:, :, ::-1]

    if mask_arr.shape[2] == org_n_z and mask_arr.shape[0] == org_n_xy:
        mask_arr = mask_arr.transpose(2, 1, 0)
    elif mask_arr.shape != (org_n_z, org_n_xy, org_n_xy):
        target = (org_n_z, org_n_xy, org_n_xy)
        for perm in permutations(range(3)):
            if tuple(mask_arr.shape[p] for p in perm) == target:
                mask_arr = mask_arr.transpose(perm)
                break

    mask_arr = np.ascontiguousarray(mask_arr)

    z_end   = min(z_start + n_z,   mask_arr.shape[0])
    row_end = min(row_start + n_xy, mask_arr.shape[1])
    col_end = min(col_start + n_xy, mask_arr.shape[2])
    z_start   = max(0, z_start)
    row_start = max(0, row_start)
    col_start = max(0, col_start)

    cropped = mask_arr[z_start:z_end, row_start:row_end, col_start:col_end]

    def _pad(arr, target, axis):
        diff = target - arr.shape[axis]
        if diff > 0:
            pad = [(0, 0)] * arr.ndim
            pad[axis] = (0, diff)
            arr = np.pad(arr, pad, mode="constant")
        return arr

    cropped = _pad(cropped, n_z, 0)[:n_z]
    cropped = _pad(cropped, n_xy, 1)[:, :n_xy]
    cropped = _pad(cropped, n_xy, 2)[:, :, :n_xy]

    return torch.from_numpy(np.ascontiguousarray(cropped.astype(np.float32)))


# -----------------------------------------------------------------
#  Resample / crop / normalize
# -----------------------------------------------------------------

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
    """Per-patient shared robust z-score across Ch0-Ch2."""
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


# -----------------------------------------------------------------
#  Per-patient processing
# -----------------------------------------------------------------

def process_patient_duke(
    pid: str,
    row_min: pd.Series,
    row_org: pd.Series,
    dce_dir: Path,
    mask_dir: Path,
    roi_size: Tuple[int, int, int],
    ftv_threshold: float,
    target_spacing: Tuple[float, float, float],
) -> dict:
    """
    Load one Duke patient's NIfTI files and return the .pt-ready dict.

    Uses raw loading (no canonical) + MAMA-MIA mask alignment.
    Pipeline: load → resample to target_spacing → FTV mask →
              tumor-centered ROI crop → normalize → Ch3 FTV concat
    """
    pre_idx   = int(float(row_min["pre"]))
    early_idx = int(float(row_min["post_early"]))
    late_idx  = int(float(row_min["post_late"]))

    s_pre,   sp = _load_dce_raw(_dce_path(dce_dir, pid, pre_idx))
    s_early, _  = _load_dce_raw(_dce_path(dce_dir, pid, early_idx))
    s_late,  _  = _load_dce_raw(_dce_path(dce_dir, pid, late_idx))

    tumor_mask = _load_mama_mia_mask(
        _mask_path(mask_dir, pid), row_min, row_org,
    ) > 0.5

    # Resample to target spacing (1mm isotropic)
    s_pre        = _resample_to_1mm(s_pre,               sp, target_spacing, is_mask=False)
    s_early      = _resample_to_1mm(s_early,              sp, target_spacing, is_mask=False)
    s_late       = _resample_to_1mm(s_late,               sp, target_spacing, is_mask=False)
    tumor_mask   = _resample_to_1mm(tumor_mask.float(),   sp, target_spacing, is_mask=True)
    tumor_mask   = tumor_mask > 0.5

    # FTV mask
    eps    = 1.0
    pe_pct = (s_early - s_pre) / s_pre.clamp(min=eps) * 100.0
    ftv    = tumor_mask & (pe_pct >= ftv_threshold)
    if ftv.sum() == 0:
        ftv = tumor_mask

    # Stack all channels for joint crop (keeps spatial alignment)
    stacked = torch.cat([
        torch.stack([s_pre, s_early, s_late], dim=0),  # (3, Z, Y, X)
        tumor_mask.float().unsqueeze(0),                 # (1, Z, Y, X)
        ftv.float().unsqueeze(0),                        # (1, Z, Y, X)
    ], dim=0)   # (5, Z, Y, X)

    stacked = _crop_roi_centered(stacked, tumor_mask, roi_size)
    stacked[3] = (stacked[3] > 0.5).float()   # re-binarize seg after padding
    stacked[4] = (stacked[4] > 0.5).float()   # re-binarize ftv after padding

    img   = stacked[:3]    # (3, Z, Y, X)
    seg   = stacked[3]     # (Z, Y, X)
    ftv_f = stacked[4]     # (Z, Y, X)

    img = _normalize_3ch(img)

    # Concatenate FTV mask as Ch3
    img = torch.cat([img, ftv_f.unsqueeze(0)], dim=0)   # (4, Z, Y, X)

    assert not torch.isnan(img).any(), f"NaN in image for {pid}"
    assert not torch.isinf(img).any(), f"Inf in image for {pid}"

    return {
        "image":      img,          # (4, Z, Y, X) float32  Ch3=FTV mask
        "seg_mask":   seg,          # (Z, Y, X)   float32  MAMA-MIA mask
        "tumor_mask": ftv_f,        # (Z, Y, X)   float32  FTV mask
        "label":      int(float(row_min["pCR"])),
        "pid":        pid,
    }


# -----------------------------------------------------------------
#  Main
# -----------------------------------------------------------------

def main():
    data_root      = Path(CFG.DATA_ROOT)
    meta_csv       = Path(CFG.METADATA_CSV)
    duke_meta      = Path(CFG.DUKE_METADATA_CSV)
    mask_dir       = Path(CFG.MASK_DIR)
    dce_dir        = data_root / "crop_min_dce"
    out_dir        = Path(CFG.PREPROCESS_DIR)
    roi_size       = CFG.ROI_SIZE
    ftv_thr        = CFG.FTV_THRESHOLD
    target_spacing = CFG.TARGET_SPACING

    out_dir.mkdir(parents=True, exist_ok=True)

    df_min = pd.read_csv(meta_csv)
    df_min["pid"] = df_min["pid"].astype(str)
    df_min = df_min[df_min["dataset"] == "duke"].copy()
    df_min = df_min.set_index("pid")

    df_org = pd.read_csv(duke_meta)
    df_org["pid"] = df_org["pid"].astype(str)
    df_org = df_org.set_index("pid")

    print(f"Metadata rows for DUKE: {len(df_min)} (min-crop), {len(df_org)} (original)")

    ok, skipped = 0, 0
    for pid in df_min.index:
        out_path = out_dir / f"{pid}.pt"

        if out_path.exists():
            print(f"  SKIP {pid} (already exists)")
            ok += 1
            continue

        row_min = df_min.loc[pid]
        if pid not in df_org.index:
            print(f"  MISS {pid} — not in duke_metadata_csv")
            skipped += 1
            continue
        row_org = df_org.loc[pid]

        pre_idx = int(float(row_min["pre"]))
        if not _dce_path(dce_dir, pid, pre_idx).exists():
            print(f"  MISS {pid} — DCE file(s) not found")
            skipped += 1
            continue

        if not _mask_path(mask_dir, pid).exists():
            print(f"  MISS {pid} — MAMA-MIA mask not found")
            skipped += 1
            continue

        pcr_val = str(row_min.get("pCR", "")).strip()
        if pcr_val in ("", "nan", "NaN"):
            print(f"  MISS {pid} — no pCR label")
            skipped += 1
            continue

        try:
            data = process_patient_duke(
                pid, row_min, row_org, dce_dir, mask_dir,
                roi_size, ftv_thr, target_spacing,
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
