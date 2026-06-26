"""
Before/after visualization of 1mm×1mm×1mm resampling for one ISPY1 patient.

Top section  — BEFORE: RAS+ canonical, native spacing
Bottom section — AFTER: resampled to 1mm isotropic

4 columns: S_pre · S_early · S_late · Tumor mask
3 rows each: axial · coronal · sagittal (at largest-tumor slice)

Usage:
    python viz_resampled_1mm.py
    python viz_resampled_1mm.py --patient ISPY1_1010
"""
import sys
sys.path.insert(0, '.')
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import nibabel as nib
import pandas as pd
from pathlib import Path

from dataset import _nii_canonical, _resample_to_1mm

ISPY1_ROOT = Path("C:/Users/kanthamnenm/Downloads/BreastDCEDL_Min_crops"
                  "/BreastDCEDL_ISPY1_min_crop/BreastDCEDL_ISPY1_min_crop")
META_CSV   = Path("C:/Users/kanthamnenm/Projects/3D-encoder-architectures"
                  "/BreastDCEDL-main/BreastDCEDL_metadata_min_crop.csv")
TARGET_SP  = (1.0, 1.0, 1.0)

# ── Patient selection ─────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--patient", default=None)
args = parser.parse_args()

df = pd.read_csv(META_CSV)
df["pid"] = df["pid"].astype(str)
spy1 = df[df["dataset"] == "spy1"]

if args.patient:
    row = spy1.set_index("pid").loc[args.patient]
    PID = args.patient
else:
    for _, row in spy1.iterrows():
        pid = str(row["pid"])
        files = [
            ISPY1_ROOT / "dce"  / f"{pid}_spy1_vis1_dce_aqc_{int(row['pre'])}.nii.gz",
            ISPY1_ROOT / "dce"  / f"{pid}_spy1_vis1_dce_aqc_{int(row['post_early'])}.nii.gz",
            ISPY1_ROOT / "dce"  / f"{pid}_spy1_vis1_dce_aqc_{int(row['post_late'])}.nii.gz",
            ISPY1_ROOT / "mask" / f"{pid}_spy1_vis1_mask.nii.gz",
        ]
        if all(f.exists() for f in files):
            PID, row = pid, row
            break
    else:
        raise RuntimeError(f"No complete ISPY1 patient found under {ISPY1_ROOT}")

pre_path   = ISPY1_ROOT / "dce"  / f"{PID}_spy1_vis1_dce_aqc_{int(row['pre'])}.nii.gz"
early_path = ISPY1_ROOT / "dce"  / f"{PID}_spy1_vis1_dce_aqc_{int(row['post_early'])}.nii.gz"
late_path  = ISPY1_ROOT / "dce"  / f"{PID}_spy1_vis1_dce_aqc_{int(row['post_late'])}.nii.gz"
mask_path  = ISPY1_ROOT / "mask" / f"{PID}_spy1_vis1_mask.nii.gz"

# ── Raw NIfTI header ──────────────────────────────────────────
raw_nii  = nib.load(str(pre_path))
raw_shape = raw_nii.shape
raw_sp    = tuple(float(v) for v in raw_nii.header.get_zooms()[:3])

# ── BEFORE: RAS+ canonical, native spacing ────────────────────
s_pre,   sp   = _nii_canonical(pre_path)
s_early, _    = _nii_canonical(early_path)
s_late,  _    = _nii_canonical(late_path)
mask,    sp_m = _nii_canonical(mask_path)
tumor_before  = (mask > 0.5).numpy()

before = {
    "S_pre":   s_pre.numpy(),
    "S_early": s_early.numpy(),
    "S_late":  s_late.numpy(),
    "Mask":    tumor_before.astype(np.float32),
}
before_shape   = s_pre.shape
before_spacing = sp

# ── AFTER: resampled to 1mm isotropic ────────────────────────
pre_r   = _resample_to_1mm(s_pre,         sp,   TARGET_SP, is_mask=False).numpy()
early_r = _resample_to_1mm(s_early,        sp,   TARGET_SP, is_mask=False).numpy()
late_r  = _resample_to_1mm(s_late,         sp,   TARGET_SP, is_mask=False).numpy()
mask_r  = (_resample_to_1mm(mask.float(), sp_m, TARGET_SP, is_mask=True) > 0.5).numpy()

after = {
    "S_pre":   pre_r,
    "S_early": early_r,
    "S_late":  late_r,
    "Mask":    mask_r.astype(np.float32),
}
after_shape   = pre_r.shape
after_spacing = TARGET_SP

print(f"Patient : {PID}  pCR={int(row['pCR'])}")
print(f"  Before : shape={before_shape}  spacing={before_spacing[0]:.2f}×"
      f"{before_spacing[1]:.2f}×{before_spacing[2]:.2f} mm")
print(f"  After  : shape={after_shape}  spacing={after_spacing[0]:.1f}×"
      f"{after_spacing[1]:.1f}×{after_spacing[2]:.1f} mm")
changed = (before_shape != after_shape)
print(f"  Shape changed: {changed}")

# ── Slice selection (shared across before/after) ───────────────
# Use the BEFORE mask to pick the best axial slice
z_best_b = int(np.argmax(tumor_before.sum(axis=(1, 2)))) if tumor_before.sum() > 0 else before_shape[0] // 2
y_mid_b  = before_shape[1] // 2
x_mid_b  = before_shape[2] // 2

# Scale slice indices to AFTER grid (in case resampling changed shape)
scale_z  = after_shape[0] / before_shape[0]
scale_y  = after_shape[1] / before_shape[1]
scale_x  = after_shape[2] / before_shape[2]

z_best_a = min(round(z_best_b * scale_z), after_shape[0] - 1)
y_mid_a  = min(round(y_mid_b  * scale_y), after_shape[1] - 1)
x_mid_a  = min(round(x_mid_b  * scale_x), after_shape[2] - 1)

# ── Helpers ───────────────────────────────────────────────────
BG  = '#0d0d0d'
PAN = '#1a1a1a'
CH_CMAPS = ['gray', 'gray', 'gray', 'Reds']


def show(ax, img_slice, mask_slice, title, cmap):
    ax.set_facecolor(PAN)
    ax.imshow(img_slice, cmap=cmap, aspect='auto', origin='lower',
              interpolation='nearest')
    if cmap != 'Reds' and mask_slice is not None and mask_slice.any():
        ax.contour(mask_slice.astype(float), levels=[0.5],
                   colors='red', linewidths=0.8)
    ax.set_title(title, color='white', fontsize=7.5, pad=3)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)


CH_NAMES = ["S_pre", "S_early", "S_late", "Mask"]

# view name → (slicer_before, slicer_after, mask_slicer_before, mask_slicer_after)
views = [
    ("Axial",
     lambda v, m: (v[z_best_b],         m[z_best_b]),
     lambda v, m: (v[z_best_a],         m[z_best_a])),
    ("Coronal",
     lambda v, m: (v[:, y_mid_b, :],    m[:, y_mid_b, :]),
     lambda v, m: (v[:, y_mid_a, :],    m[:, y_mid_a, :])),
    ("Sagittal",
     lambda v, m: (v[:, :, x_mid_b],    m[:, :, x_mid_b]),
     lambda v, m: (v[:, :, x_mid_a],    m[:, :, x_mid_a])),
]

# ── Figure: 6 rows × 4 cols  (3 before + 3 after) ────────────
fig = plt.figure(figsize=(16, 20), facecolor=BG)
sp_b_str = f"{before_spacing[0]:.2f}×{before_spacing[1]:.2f}×{before_spacing[2]:.2f} mm"
sp_a_str = f"{after_spacing[0]:.1f}×{after_spacing[1]:.1f}×{after_spacing[2]:.1f} mm"
fig.suptitle(
    f"Resampling: {before_shape} @ {sp_b_str}  →  {after_shape} @ {sp_a_str}\n"
    f"Patient: {PID}  ·  pCR={int(row['pCR'])}  ·  "
    f"{'Shape UNCHANGED (already isotropic)' if not changed else 'Shape changed'}",
    color='white', fontsize=11, fontweight='bold', y=0.998,
)

gs = gridspec.GridSpec(7, 4, figure=fig,
                       hspace=0.38, wspace=0.15,
                       left=0.08, right=0.98, top=0.96, bottom=0.01)

# Row 0: column headers
for ci, ch_name in enumerate(CH_NAMES):
    ax = fig.add_subplot(gs[0, ci])
    ax.set_facecolor('#111')
    ax.text(0.5, 0.5, f"Ch{ci}: {ch_name}", ha='center', va='center',
            color='cyan', fontsize=10, fontweight='bold',
            transform=ax.transAxes)
    ax.axis('off')

# Rows 1-3: BEFORE
for row_i, (view_name, slicer_b, _) in enumerate(views):
    for ci, ch_name in enumerate(CH_NAMES):
        ax = fig.add_subplot(gs[row_i + 1, ci])
        vol_sl, msk_sl = slicer_b(before[ch_name], tumor_before)
        show(ax, vol_sl, msk_sl, "", CH_CMAPS[ci])
        if ci == 0:
            ax.set_ylabel(f"{view_name}", color='deepskyblue', fontsize=9, labelpad=4)

# Divider row (row 4): label
ax_div = fig.add_subplot(gs[4, :])
ax_div.set_facecolor('#111')
ax_div.text(0.02, 0.5, f"BEFORE  {before_shape}  {sp_b_str}  (RAS+ canonical)",
            va='center', color='deepskyblue', fontsize=9, fontweight='bold',
            transform=ax_div.transAxes)
ax_div.text(0.52, 0.5, f"AFTER  {after_shape}  {sp_a_str}  (1mm isotropic)",
            va='center', color='limegreen', fontsize=9, fontweight='bold',
            transform=ax_div.transAxes)
ax_div.axis('off')

# Section labels on left margin
fig.text(0.005, 0.73, "BEFORE\nnative\nspacing",
         color='deepskyblue', fontsize=8, fontweight='bold',
         va='center', rotation=90)
fig.text(0.005, 0.27, "AFTER\n1mm\nisotropic",
         color='limegreen', fontsize=8, fontweight='bold',
         va='center', rotation=90)

# Rows 5-7: AFTER
for row_i, (view_name, _, slicer_a) in enumerate(views):
    for ci, ch_name in enumerate(CH_NAMES):
        ax = fig.add_subplot(gs[row_i + 4, ci])
        vol_sl, msk_sl = slicer_a(after[ch_name], mask_r)
        show(ax, vol_sl, msk_sl, "", CH_CMAPS[ci])
        if ci == 0:
            ax.set_ylabel(f"{view_name}", color='limegreen', fontsize=9, labelpad=4)

# Row index annotations
for row_i, (view_name, _, _) in enumerate(views):
    slice_idx_b = [z_best_b, y_mid_b, x_mid_b][row_i]
    slice_idx_a = [z_best_a, y_mid_a, x_mid_a][row_i]
    fig.text(0.98, 0.895 - row_i * 0.165,
             f"slice={slice_idx_b}", color='deepskyblue',
             fontsize=7, ha='right', va='center')
    fig.text(0.98, 0.340 - row_i * 0.100,
             f"slice={slice_idx_a}", color='limegreen',
             fontsize=7, ha='right', va='center')

out = Path(f"viz_1mm_{PID}.png")
plt.savefig(out, dpi=140, bbox_inches='tight', facecolor=BG)
print(f"Saved: {out.resolve()}")
