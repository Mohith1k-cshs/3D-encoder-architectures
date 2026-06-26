"""
viz_swin_preprocess_ispy1.py  --  Preprocessing pipeline visualization (ISPY1_1219).

Shows 5 stages of the Swin preprocessing pipeline as a dark-theme figure:
  Stage 1: Raw NIfTI (full volume, largest-tumor axial slice)
  Stage 2: RAS+ reorientation + 1mm resample (no-op for ISPY1 — annotated)
  Stage 3: FTV mask generation (PE% map + FTV overlay)
  Stage 4: Tumor-centered ROI crop  →  (32, 64, 64)
  Stage 5: Normalized 4-channel input (3 views: axial / coronal / sagittal)

Output: viz_swin_preprocess_ISPY1_1219.png
"""
import sys
sys.path.insert(0, ".")

import numpy as np
import torch
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches

from pathlib import Path

from preprocess import _nii_canonical, _resample_to_1mm, _crop_roi_centered, _normalize_3ch
from config import CFG

# ─────────────────────────────────────────────────────────────────
#  Patient / paths
# ─────────────────────────────────────────────────────────────────

PID      = "ISPY1_1219"
DATASET  = "spy1"
PRE_IDX, EARLY_IDX, LATE_IDX = 0, 1, 2
DATA_ROOT = Path(
    "C:/Users/kanthamnenm/Downloads/BreastDCEDL_Min_crops"
    "/BreastDCEDL_ISPY1_min_crop/BreastDCEDL_ISPY1_min_crop"
)

def dce_path(t): return DATA_ROOT / "dce" / f"{PID}_{DATASET}_vis1_dce_aqc_{t}.nii.gz"
def mask_path():  return DATA_ROOT / "mask" / f"{PID}_{DATASET}_vis1_mask.nii.gz"

# ─────────────────────────────────────────────────────────────────
#  Run pipeline step by step, capturing intermediates
# ─────────────────────────────────────────────────────────────────

# Stage 1: Raw NIfTI
raw_nii   = nib.load(str(dce_path(PRE_IDX)))
raw_pre   = np.ascontiguousarray(raw_nii.get_fdata(dtype=np.float32))
raw_sp    = tuple(float(v) for v in raw_nii.header.get_zooms()[:3])

# (keep for display only — actual pipeline uses _nii_canonical)
raw_early_arr = nib.load(str(dce_path(EARLY_IDX))).get_fdata(dtype=np.float32).astype(np.float32)
raw_late_arr  = nib.load(str(dce_path(LATE_IDX))).get_fdata(dtype=np.float32).astype(np.float32)
raw_mask_nii  = nib.load(str(mask_path()))
raw_mask_arr  = (raw_mask_nii.get_fdata(dtype=np.float32) > 0.5).astype(np.float32)

# Stage 2: RAS+ reorient + 1mm resample
s_pre,   sp   = _nii_canonical(dce_path(PRE_IDX))
s_early, _    = _nii_canonical(dce_path(EARLY_IDX))
s_late,  _    = _nii_canonical(dce_path(LATE_IDX))
mask,    sp_m = _nii_canonical(mask_path())
mask_bin = mask > 0.5

s_pre_r   = _resample_to_1mm(s_pre,              sp,   CFG.TARGET_SPACING, is_mask=False)
s_early_r = _resample_to_1mm(s_early,            sp,   CFG.TARGET_SPACING, is_mask=False)
s_late_r  = _resample_to_1mm(s_late,             sp,   CFG.TARGET_SPACING, is_mask=False)
mask_r    = _resample_to_1mm(mask_bin.float(),   sp_m, CFG.TARGET_SPACING, is_mask=True) > 0.5

ras_shape = tuple(s_pre_r.shape)
ras_sp    = CFG.TARGET_SPACING

# Stage 3: FTV mask
eps    = 1.0
pe_pct = (s_early_r - s_pre_r) / s_pre_r.clamp(min=eps) * 100.0
ftv    = mask_r & (pe_pct >= CFG.FTV_THRESHOLD)
if ftv.sum() == 0:
    ftv = mask_r
    ftv_fallback = True
else:
    ftv_fallback = False

# Stage 4: Tumor-centered ROI crop
stacked = torch.cat([
    torch.stack([s_pre_r, s_early_r, s_late_r], dim=0),
    mask_r.float().unsqueeze(0),
    ftv.float().unsqueeze(0),
], dim=0)   # (5, Z, Y, X)
stacked = _crop_roi_centered(stacked, mask_r, CFG.ROI_SIZE)
stacked[3] = (stacked[3] > 0.5).float()
stacked[4] = (stacked[4] > 0.5).float()

img_crop  = stacked[:3]
seg_crop  = stacked[3]
ftv_crop  = stacked[4]

# Stage 5: Normalize
img_norm = img_crop.clone()
img_norm = _normalize_3ch(img_norm)
img_norm = torch.cat([img_norm, ftv_crop.unsqueeze(0)], dim=0)   # (4, D, H, W)

# ─────────────────────────────────────────────────────────────────
#  Slice selection (shared across stages, best tumor axial slice)
# ─────────────────────────────────────────────────────────────────

def best_axial(mask_np):
    if mask_np.sum() > 0:
        return int(np.argmax(mask_np.sum(axis=(1, 2))))
    return mask_np.shape[0] // 2

# Raw volume: mask may be (X, Y, Z) — use first axis with most mask voxels
rz_raw = best_axial(raw_mask_arr if raw_mask_arr.ndim == 3 else raw_mask_arr.transpose(2, 0, 1))
rz_ras = best_axial(mask_r.numpy())
rz_roi = best_axial(ftv_crop.numpy())

ry_roi = CFG.ROI_SIZE[1] // 2
rx_roi = CFG.ROI_SIZE[2] // 2

# ─────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────

BG   = '#0d0d0d'
PAN  = '#141414'

def _norm_display(arr):
    lo, hi = np.percentile(arr, 1), np.percentile(arr, 99)
    return np.clip((arr - lo) / max(hi - lo, 1e-8), 0, 1)

def _show(ax, img, title, cmap='gray', mask=None, mask_color='red', vmin=None, vmax=None):
    ax.set_facecolor(PAN)
    ax.imshow(img, cmap=cmap, aspect='auto', origin='lower',
              interpolation='nearest', vmin=vmin, vmax=vmax)
    if mask is not None and mask.any():
        ax.contour(mask.astype(float), levels=[0.5],
                   colors=mask_color, linewidths=0.7)
    ax.set_title(title, color='white', fontsize=7, pad=2)
    ax.axis('off')

def _label(ax, txt, color='deepskyblue'):
    ax.set_facecolor('#111')
    ax.text(0.5, 0.5, txt, ha='center', va='center',
            color=color, fontsize=9, fontweight='bold',
            transform=ax.transAxes, wrap=True)
    ax.axis('off')


# ─────────────────────────────────────────────────────────────────
#  Figure layout
# ─────────────────────────────────────────────────────────────────
# Rows  :  0=col headers, 1=S1 raw, 2=S2 ras, 3=S3 ftv, 4=S4 crop, 5=S5_axial, 6=S5_cor, 7=S5_sag
# Cols  :  0=label, 1=ch0, 2=ch1, 3=ch2, 4=ch3/extra

NROWS, NCOLS = 8, 5
fig = plt.figure(figsize=(18, 22), facecolor=BG)
gs  = gridspec.GridSpec(NROWS, NCOLS, figure=fig,
                        hspace=0.35, wspace=0.12,
                        left=0.06, right=0.99, top=0.97, bottom=0.01)

fig.suptitle(
    f"Swin-Transformer Preprocessing Pipeline  ·  Patient: {PID}  ·  pCR=0\n"
    f"ROI: {CFG.ROI_SIZE}  |  Spacing: {CFG.TARGET_SPACING} mm  |  "
    f"FTV threshold: {CFG.FTV_THRESHOLD}%",
    color='white', fontsize=11, fontweight='bold', y=0.993,
)

# ── Row 0: column headers ──────────────────────────────────────
for ci, hdr in enumerate(["Stage", "Ch0 · S_pre", "Ch1 · S_early", "Ch2 · S_late", "Ch3 · Mask/FTV"]):
    ax = fig.add_subplot(gs[0, ci])
    ax.set_facecolor('#111')
    ax.text(0.5, 0.5, hdr, ha='center', va='center',
            color='cyan', fontsize=9, fontweight='bold',
            transform=ax.transAxes)
    ax.axis('off')


# ── Stage 1: Raw NIfTI ────────────────────────────────────────
ax = fig.add_subplot(gs[1, 0])
_label(ax,
    f"Stage 1\nRaw NIfTI\nshape={raw_pre.shape}\nsp={raw_sp[0]:.2f}×{raw_sp[1]:.2f}×{raw_sp[2]:.2f}mm",
    'deepskyblue')

# Raw volumes are (Z, Y, X) or (X, Y, Z) — pick the axial slice based on shape
def _raw_slice(arr, z):
    if arr.ndim == 3:
        # Use raw_pre reference shape for index
        return arr[min(z, arr.shape[0]-1)]
    return arr[:, :, min(z, arr.shape[2]-1)]

raws = [raw_pre, raw_early_arr, raw_late_arr, raw_mask_arr]
for ci, arr in enumerate(raws):
    z = min(rz_raw, arr.shape[0] - 1)
    sl = arr[z]
    cmap = 'Reds' if ci == 3 else 'gray'
    ax = fig.add_subplot(gs[1, ci + 1])
    _show(ax, _norm_display(sl) if ci < 3 else sl, f"z={z}", cmap=cmap)


# ── Stage 2: RAS+ reoriented + 1mm resample ──────────────────
ax = fig.add_subplot(gs[2, 0])
_label(ax,
    f"Stage 2\nRAS+ + 1mm\nresample\n{ras_shape}\n(no-op: already 1mm)",
    'deepskyblue')

volumes_ras = [s_pre_r.numpy(), s_early_r.numpy(), s_late_r.numpy(), mask_r.float().numpy()]
msk_ras     = mask_r.numpy()
for ci, arr in enumerate(volumes_ras):
    z = min(rz_ras, arr.shape[0] - 1)
    sl = arr[z]
    cmap = 'Reds' if ci == 3 else 'gray'
    ax = fig.add_subplot(gs[2, ci + 1])
    _show(ax, _norm_display(sl) if ci < 3 else sl, f"z={z}", cmap=cmap,
          mask=None if ci == 3 else msk_ras[z])


# ── Stage 3: FTV mask generation ─────────────────────────────
ax = fig.add_subplot(gs[3, 0])
_label(ax,
    f"Stage 3\nFTV mask\nPE% ≥ {CFG.FTV_THRESHOLD}%\nFTV voxels={int(ftv.sum()):,}"
    + ("\n(fallback: no PE≥thr)" if ftv_fallback else ""),
    'deepskyblue')

# Col1: pre, Col2: early, Col3: PE% map (clipped 0-200%), Col4: FTV mask
z_ftv = min(rz_ras, pe_pct.shape[0] - 1)
for ci, (arr, title, cmap, vmin, vmax) in enumerate([
    (s_pre_r.numpy(),    f"S_pre z={z_ftv}",   'gray',    None, None),
    (s_early_r.numpy(),  f"S_early z={z_ftv}", 'gray',    None, None),
    (pe_pct.numpy(),     f"PE% map z={z_ftv}", 'RdYlGn',  0,    200),
    (ftv.float().numpy(),f"FTV mask z={z_ftv}",'hot',     None, None),
]):
    ax = fig.add_subplot(gs[3, ci + 1])
    sl = arr[z_ftv]
    if ci == 2:   # PE% map — overlay tumor boundary
        _show(ax, sl, title, cmap=cmap, vmin=vmin, vmax=vmax,
              mask=mask_r.numpy()[z_ftv], mask_color='white')
    elif ci == 3:
        _show(ax, sl, title, cmap=cmap)
    else:
        _show(ax, _norm_display(sl), title, cmap=cmap,
              mask=ftv.numpy()[z_ftv], mask_color='cyan')


# ── Stage 4: Tumor-centered ROI crop ─────────────────────────
ax = fig.add_subplot(gs[4, 0])
_label(ax,
    f"Stage 4\nROI crop\n{CFG.ROI_SIZE}\ntumor-centered",
    'limegreen')

z_c = min(rz_roi, img_crop.shape[1] - 1)
for ci, (arr, title) in enumerate([
    (img_crop[0].numpy(), f"S_pre z={z_c}"),
    (img_crop[1].numpy(), f"S_early z={z_c}"),
    (img_crop[2].numpy(), f"S_late z={z_c}"),
    (seg_crop.numpy(),    f"Seg mask z={z_c}"),
]):
    ax = fig.add_subplot(gs[4, ci + 1])
    sl = arr[z_c]
    cmap = 'Reds' if ci == 3 else 'gray'
    _show(ax, _norm_display(sl) if ci < 3 else sl, title, cmap=cmap,
          mask=None if ci == 3 else seg_crop.numpy()[z_c])


# ── Stage 5: Normalized 4-ch input  (3 views) ────────────────
view_labels = ["Axial", "Coronal", "Sagittal"]
slices = [
    [img_norm[c][rz_roi] for c in range(4)],
    [img_norm[c][:, ry_roi, :] for c in range(4)],
    [img_norm[c][:, :, rx_roi] for c in range(4)],
]
view_rows = [5, 6, 7]

for row_i, (view, slcs) in enumerate(zip(view_labels, slices)):
    ax = fig.add_subplot(gs[view_rows[row_i], 0])
    _label(ax, f"Stage 5\nNormalized\n{view}", 'limegreen')
    for ci, sl in enumerate(slcs):
        ax = fig.add_subplot(gs[view_rows[row_i], ci + 1])
        sl_np = sl.numpy()
        if ci == 3:   # FTV mask — binary
            _show(ax, sl_np, f"FTV {view}", cmap='hot')
        else:
            _show(ax, sl_np, f"Ch{ci} {view}", cmap='gray')

# ── Stage labels on left margin ───────────────────────────────
stage_y   = [0.917, 0.79, 0.645, 0.515, 0.363, 0.233, 0.103]
stage_txt = ["S1\nRaw", "S2\nRAS+\n1mm", "S3\nFTV", "S4\nROI\ncrop",
             "S5\nNorm\nAxial", "S5\nNorm\nCoro", "S5\nNorm\nSag"]
for y, txt in zip(stage_y, stage_txt):
    fig.text(0.004, y, txt, color='deepskyblue' if y > 0.5 else 'limegreen',
             fontsize=7, fontweight='bold', va='center', ha='left', rotation=0)

# ─────────────────────────────────────────────────────────────────
#  Save
# ─────────────────────────────────────────────────────────────────

out = Path(f"viz_swin_preprocess_{PID}.png")
plt.savefig(out, dpi=140, bbox_inches='tight', facecolor=BG)
print(f"Saved: {out.resolve()}")
print(f"  Raw shape  : {raw_pre.shape}  spacing={raw_sp}")
print(f"  RAS shape  : {ras_shape}  spacing={ras_sp}")
print(f"  ROI shape  : {tuple(img_norm.shape)}  (after crop + norm)")
print(f"  FTV voxels : {int(ftv.sum()):,}")
