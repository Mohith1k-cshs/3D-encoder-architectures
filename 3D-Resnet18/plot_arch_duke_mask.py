"""
plot_arch_duke_mask.py
Duke Diagram 1 — MAMA-MIA Mask Alignment Pipeline.

Shows the complete coordinate-transformation chain that maps a
full-volume MAMA-MIA segmentation mask into the min-crop DCE voxel grid,
as implemented in dataset_duke.py _load_mama_mia_mask().

Generates: arch_duke_mask.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patches as mpatches
import numpy as np

P = dict(
    bg      = "#17202A",
    nifti   = "#1A5276",
    flip    = "#117A65",
    trans   = "#6C3483",
    meta    = "#784212",
    crop    = "#1E8449",
    pad     = "#154360",
    out     = "#922B21",
    formula = "#2C3E50",
    txt     = "white",
    stxt    = "#D5D8DC",
    sep     = "#566573",
    tag     = "#F2F3F4",
)

FIG_W, FIG_H = 14, 24

def fig_ax():
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.axis("off")
    fig.patch.set_facecolor(P["bg"])
    ax.set_facecolor(P["bg"])
    return fig, ax


def box(ax, cx, cy, w, h, title, subtitle="", color="#1A5276",
        title_fs=9.5, sub_fs=7.8):
    r = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                       boxstyle="round,pad=0.12",
                       facecolor=color, edgecolor="#ECF0F1",
                       linewidth=1.4, zorder=3)
    ax.add_patch(r)
    ty = cy + (h * 0.16 if subtitle else 0)
    ax.text(cx, ty, title, ha="center", va="center",
            fontsize=title_fs, color=P["txt"], fontweight="bold",
            zorder=4, multialignment="center")
    if subtitle:
        ax.text(cx, cy - h * 0.28, subtitle, ha="center", va="center",
                fontsize=sub_fs, color=P["stxt"], zorder=4,
                multialignment="center", style="italic")


def shape_tag(ax, cx, cy, text, color=None):
    bg = color or P["tag"]
    ax.text(cx, cy, text, ha="center", va="center", fontsize=7.2,
            color="#222", zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=bg,
                      edgecolor="#AAA", linewidth=0.8))


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color="#ECF0F1",
                                lw=1.8, connectionstyle="arc3,rad=0"),
                zorder=2)


def hline(ax, y, x0=0.8, x1=13.2):
    ax.plot([x0, x1], [y, y], color=P["sep"], lw=0.7,
            linestyle="--", zorder=1, alpha=0.45)


def sec(ax, y, text):
    ax.text(0.55, y, text, ha="left", va="center",
            fontsize=8, color="#85929E", fontstyle="italic", zorder=5)


# ──────────────────────────────────────────────────────────────────────────
fig, ax = fig_ax()
CX = FIG_W / 2
BW = 10.4
BH = 0.82
Y  = FIG_H - 0.85
DY = 1.05

# Title
ax.text(CX, Y, "Duke Pipeline — Diagram 1",
        ha="center", va="center", fontsize=15, color="white",
        fontweight="bold", zorder=5)
ax.text(CX, Y - 0.55, "MAMA-MIA Mask Alignment  ·  dataset_duke.py : _load_mama_mia_mask()",
        ha="center", va="center", fontsize=10, color="#85929E", zorder=5)
Y -= 1.3

# ── INPUTS (two parallel sources) ─────────────────────────────────────────
hline(ax, Y + 0.45)
sec(ax, Y + 0.35, "0 · TWO-SOURCE INPUT")

half = BW / 2 - 0.3
lx = CX - half / 2 - 0.3
rx = CX + half / 2 + 0.3

box(ax, lx, Y, half, 0.9,
    "Min-Crop DCE NIfTI",
    "{pid}_duke_dce_aqc_{idx}.nii.gz\n"
    "Dir: crop_min_dce/\n"
    "Raw load — identity affine, NO canonical",
    color=P["nifti"], sub_fs=7.3)
shape_tag(ax, lx, Y - 0.58, "(n_z, n_xy, n_xy)")

box(ax, rx, Y, half, 0.9,
    "MAMA-MIA Mask NIfTI",
    "DUKE_{num}.nii.gz\n"
    "Dir: MAMA_MIA_ALL_Tumor_Segmentations/\n"
    "Full-volume segmentation",
    color=P["nifti"], sub_fs=7.3)
shape_tag(ax, rx, Y - 0.58, "(n_xy, n_xy, n_z)")

# joining arrow
Y -= DY + 0.15
arrow(ax, lx, Y + 0.3, CX - 0.5, Y + 0.05)
arrow(ax, rx, Y + 0.3, CX + 0.5, Y + 0.05)

# ── AFFINE AUDIT ───────────────────────────────────────────────────────────
hline(ax, Y + 0.02)
sec(ax, Y - 0.08, "1 · AFFINE DIAGONAL AUDIT")
Y -= 0.45
box(ax, CX, Y, BW, 0.88,
    "Read Affine from mask_nii.affine",
    "Typical Duke MAMA-MIA affine diagonal:  (−0.5859,  +0.5859,  −1.3000)\n"
    "aff[0,0] < 0  →  i-axis is reversed   (col direction)\n"
    "aff[1,1] > 0  →  j-axis is direct     (row direction — no flip needed)\n"
    "aff[2,2] < 0  →  k-axis is reversed   (z direction)",
    color=P["meta"], sub_fs=7.5)
Y -= DY + 0.05
arrow(ax, CX, Y + 0.38, CX, Y + 0.1)

# ── AXIS FLIPS ─────────────────────────────────────────────────────────────
hline(ax, Y + 0.07)
sec(ax, Y - 0.03, "2 · CONDITIONAL AXIS FLIPS")
Y -= 0.45
box(ax, CX, Y, BW, 0.78,
    "if aff[0,0] < 0:   mask_arr = mask_arr[::-1, :, :]   # flip i (col)",
    "if aff[2,2] < 0:   mask_arr = mask_arr[:, :, ::-1]   # flip k (z)\n"
    "aff[1,1] > 0  →  j-axis maps directly to row  →  NO flip on axis 1",
    color=P["flip"], sub_fs=7.5)
Y -= DY
arrow(ax, CX, Y + 0.42, CX, Y + 0.12)

# ── TRANSPOSE ──────────────────────────────────────────────────────────────
hline(ax, Y + 0.08)
sec(ax, Y - 0.02, "3 · TRANSPOSE TO (z, row, col)")
Y -= 0.42
box(ax, CX, Y, BW, 0.88,
    "Transpose  (n_xy, n_xy, n_z)  →  (n_z, n_xy, n_xy)",
    "Primary path:  if shape[2] == org_n_z and shape[0] == org_n_xy:\n"
    "                   mask_arr = mask_arr.transpose(2, 1, 0)\n"
    "Fallback:      permutations(range(3)) — try all 6 axis orderings\n"
    "               pick the one matching target (org_n_z, org_n_xy, org_n_xy)",
    color=P["trans"], sub_fs=7.5)
shape_tag(ax, CX + BW / 2 + 1.1, Y, "(n_z, n_xy, n_xy)")
Y -= DY + 0.05
arrow(ax, CX, Y + 0.42, CX, Y + 0.12)

# ── COORDINATE OFFSETS ─────────────────────────────────────────────────────
hline(ax, Y + 0.08)
sec(ax, Y - 0.02, "4 · COMPUTE CROP OFFSETS  (two-CSV lookup)")
Y -= 0.42
box(ax, CX, Y, BW, 1.05,
    "BreastDCEDL_duke_metadata.csv  (original full-volume)",
    "org_mask_start, org_sraw, org_scol, org_n_z, org_n_xy",
    color=P["meta"], sub_fs=7.8)
Y -= 0.62
ax.text(CX, Y + 0.15,
        "z_start   = org_mask_start − crop_mask_start\n"
        "row_start = org_sraw       − crop_sraw\n"
        "col_start = org_scol       − crop_scol",
        ha="center", va="center", fontsize=9, color="#F0B27A",
        fontweight="bold", zorder=5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#1B2631",
                  edgecolor="#F0B27A", linewidth=1.2))
Y -= 0.45
box(ax, CX, Y, BW, 0.82,
    "BreastDCEDL_metadata_min_crop.csv  (min-crop target)",
    "crop_mask_start, crop_sraw, crop_scol, n_z (crop depth), n_xy (crop size)",
    color=P["meta"], sub_fs=7.8)
Y -= DY
arrow(ax, CX, Y + 0.42, CX, Y + 0.12)

# ── CROP + CLAMP ───────────────────────────────────────────────────────────
hline(ax, Y + 0.08)
sec(ax, Y - 0.02, "5 · CROP WITH BOUNDARY CLAMP")
Y -= 0.42
box(ax, CX, Y, BW, 0.88,
    "Crop  mask_arr[z_start:z_end, row_start:row_end, col_start:col_end]",
    "z_end   = min(z_start   + n_z,  shape[0])    z_start   = max(0, z_start)\n"
    "row_end = min(row_start + n_xy, shape[1])    row_start = max(0, row_start)\n"
    "col_end = min(col_start + n_xy, shape[2])    col_start = max(0, col_start)",
    color=P["crop"], sub_fs=7.5)
Y -= DY
arrow(ax, CX, Y + 0.42, CX, Y + 0.12)

# ── PAD + EXACT SIZE ───────────────────────────────────────────────────────
hline(ax, Y + 0.08)
sec(ax, Y - 0.02, "6 · PAD TO EXACT SIZE  (handles edge patients)")
Y -= 0.42
box(ax, CX, Y, BW, 0.78,
    "Zero-pad any axis that is short, then hard-clip to exact target",
    "np.pad(arr, [(0, diff)], mode='constant')  →  [:n_z, :n_xy, :n_xy]\n"
    "Ensures output always has shape (n_z, n_xy, n_xy) = min-crop grid",
    color=P["pad"], sub_fs=7.5)
shape_tag(ax, CX + BW / 2 + 1.1, Y, "(n_z, n_xy, n_xy)")
Y -= DY
arrow(ax, CX, Y + 0.42, CX, Y + 0.12)

# ── KNOWN OFFSET NOTE ─────────────────────────────────────────────────────
hline(ax, Y + 0.08)
sec(ax, Y - 0.02, "7 · KNOWN REGISTRATION OFFSET  (documented artifact)")
Y -= 0.42
box(ax, CX, Y, BW, 0.78,
    "~7-voxel y-axis (row) translation offset is expected and documented",
    "dataset_duke.py line 25-26:  'row_duke ≈ j_mama  [~7-voxel translation\n"
    "offset due to unknown DCE y-origin]'  →  mask may appear slightly\n"
    "outside BreastDCEDL bounding box — NOT a bug",
    color="#7D6608", sub_fs=7.5)
Y -= DY
arrow(ax, CX, Y + 0.42, CX, Y + 0.12)

# ── OUTPUT ────────────────────────────────────────────────────────────────
hline(ax, Y + 0.08)
sec(ax, Y - 0.02, "8 · OUTPUT")
Y -= 0.42
box(ax, CX, Y, BW, 0.78,
    "Aligned binary tumor mask  →  torch.Tensor  float32",
    "Shape: (n_z, n_xy, n_xy)  in min-crop DCE voxel grid\n"
    "Returns: torch.from_numpy(np.ascontiguousarray(cropped.astype(float32)))",
    color=P["out"])
shape_tag(ax, CX + BW / 2 + 1.1, Y, "(n_z, n_xy, n_xy)")

# ── FTV step (follows mask alignment) ─────────────────────────────────────
Y -= DY
arrow(ax, CX, Y + 0.42, CX, Y + 0.12)
hline(ax, Y + 0.08)
sec(ax, Y - 0.02, "9 · FTV COMPUTATION  (uses aligned mask)")
Y -= 0.42
box(ax, CX, Y, BW, 0.88,
    "Functional Tumor Volume  (FTV) mask",
    "tumor_mask = aligned_mask > 0.5\n"
    "pe_pct = (S_early − S_pre) / S_pre.clamp(min=1.0) × 100.0\n"
    "ftv    = tumor_mask & (pe_pct ≥ ftv_threshold=70.0)\n"
    "if ftv.sum() == 0:  ftv = tumor_mask  [fallback — no enhancement filter]",
    color=P["flip"], sub_fs=7.6)

# ── Footer ────────────────────────────────────────────────────────────────
ax.text(CX, 0.38,
        "Only patients with MAMA-MIA mask + pCR label are used for training  "
        "·  279 neo-adjuvant Duke patients  ·  dataset_duke.py",
        ha="center", va="center", fontsize=7.5, color="#85929E", zorder=5)

plt.tight_layout(pad=0.2)
out = "arch_duke_mask.png"
plt.savefig(out, dpi=160, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print(f"Saved: {out}")
