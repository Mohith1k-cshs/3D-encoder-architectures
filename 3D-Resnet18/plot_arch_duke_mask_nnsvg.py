"""
plot_arch_duke_mask_nnsvg.py
NN-SVG-style Duke Pipeline Diagram 1 — MAMA-MIA Mask Alignment.

White background, clean rounded FancyBboxPatch boxes with colored left border bar.
Vertical flowchart layout.

Generates: arch_duke_mask_nnsvg.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

# ── Palette ──────────────────────────────────────────────────────────────────
C_BLUE   = "#4A90D9"
C_GREEN  = "#5BA85B"
C_PURPLE = "#8E6BB5"
C_ORANGE = "#E8943A"
C_RED    = "#E87070"
C_GOLD   = "#D4A017"

FIG_W, FIG_H = 16, 22

# ── Step box with colored left border ────────────────────────────────────────
def step_box(ax, cx, cy, w, h, border_color, step_num, title, lines, fs_title=8.8, fs_body=7.5):
    """Draw a white rounded box with colored left border bar and step circle."""
    left = cx - w / 2
    top  = cy + h / 2
    bot  = cy - h / 2

    # White background box
    r = FancyBboxPatch((left, bot), w, h,
                       boxstyle="round,pad=0.08",
                       facecolor="white", edgecolor="#CCCCCC",
                       linewidth=1.0, zorder=3)
    ax.add_patch(r)

    # Colored left border bar (4px = ~0.06 figure units)
    bar_w = 0.18
    bar = FancyBboxPatch((left, bot + 0.04), bar_w, h - 0.08,
                         boxstyle="round,pad=0.01",
                         facecolor=border_color, edgecolor="none",
                         linewidth=0, zorder=4)
    ax.add_patch(bar)

    # Step number circle
    circle = plt.Circle((left - 0.38, cy), 0.26,
                         color=border_color, zorder=5)
    ax.add_patch(circle)
    ax.text(left - 0.38, cy, str(step_num),
            ha="center", va="center", fontsize=8.5,
            color="white", fontweight="bold", zorder=6)

    # Title
    text_x = left + bar_w + 0.20
    ax.text(text_x, cy + (h * 0.18 if lines else 0),
            title, ha="left", va="center",
            fontsize=fs_title, color="black", fontweight="bold",
            zorder=5, wrap=False)

    # Body lines
    if lines:
        n = len(lines)
        for k, line in enumerate(lines):
            line_y = cy - h * 0.08 - (k - (n - 1) / 2.0) * (h * 0.28 / max(n, 1))
            ax.text(text_x, line_y - h * 0.12,
                    line, ha="left", va="center",
                    fontsize=fs_body, color="#444444", zorder=5,
                    family="monospace")

# ── Arrow between boxes ────────────────────────────────────────────────────────
def vflow_arrow(ax, cx, y_top, y_bot):
    ax.annotate("", xy=(cx, y_bot), xytext=(cx, y_top),
                arrowprops=dict(arrowstyle="->", color="#555555",
                                lw=2.0, connectionstyle="arc3,rad=0"),
                zorder=2)

# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, FIG_H)
ax.axis("off")
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

CX  = FIG_W / 2
BW  = 13.2   # box width
GAP = 0.38   # vertical gap between boxes

# Title
ax.text(CX, FIG_H - 0.30,
        "Duke Pipeline — Diagram 1",
        ha="center", va="top", fontsize=14,
        color="black", fontweight="bold", zorder=6)
ax.text(CX, FIG_H - 0.72,
        "MAMA-MIA Mask Alignment",
        ha="center", va="top", fontsize=11,
        color="#333333", fontweight="bold", zorder=6)
ax.text(CX, FIG_H - 1.05,
        "dataset_duke.py : _load_mama_mia_mask()",
        ha="center", va="top", fontsize=9,
        color="#666666", zorder=6)

# ── Step definitions ──────────────────────────────────────────────────────────
steps = [
    # (height, border_color, step_num, title, [body lines])
    (1.30, C_BLUE,   1, "TWO-SOURCE INPUT",
     [
        "Min-Crop DCE NIfTI:    {pid}_duke_dce_aqc_{idx}.nii.gz    shape (n_z, n_xy, n_xy)",
        "MAMA-MIA Mask NIfTI:   DUKE_{num}.nii.gz                  shape (n_xy, n_xy, n_z)",
     ]),
    (1.30, C_ORANGE, 2, "AFFINE DIAGONAL AUDIT",
     [
        "aff = mask_nii.affine diagonal: (-0.5859, +0.5859, -1.3000)",
        "aff[0,0]<0 -> flip i   |   aff[2,2]<0 -> flip k   |   aff[1,1]>0 -> NO flip j",
     ]),
    (1.30, C_GREEN,  3, "CONDITIONAL AXIS FLIPS",
     [
        "if aff[0,0] < 0:  mask_arr = mask_arr[::-1, :, :]   # reverse i-axis (col)",
        "if aff[2,2] < 0:  mask_arr = mask_arr[:, :, ::-1]   # reverse k-axis (z)",
     ]),
    (1.55, C_PURPLE, 4, "TRANSPOSE -> (z, row, col)",
     [
        "Primary:  shape[2]==org_n_z and shape[0]==org_n_xy  ->  transpose(2,1,0)",
        "Fallback: try all permutations to match (org_n_z, org_n_xy, org_n_xy)",
     ]),
    (1.80, C_ORANGE, 5, "COMPUTE CROP OFFSETS",
     [
        "z_start   = org_mask_start  -  crop_mask_start",
        "row_start = org_sraw        -  crop_sraw",
        "col_start = org_scol        -  crop_scol",
        "Source:  BreastDCEDL_duke_metadata.csv (original)  +  BreastDCEDL_metadata_min_crop.csv (crop)",
     ]),
    (1.30, C_GREEN,  6, "CROP WITH BOUNDARY CLAMP",
     [
        "mask_arr[z_start:z_end, row_start:row_end, col_start:col_end]",
        "All starts clamped >= 0;  ends clamped <= shape[axis]",
     ]),
    (1.30, C_GREEN,  7, "ZERO-PAD + HARD-CLIP",
     [
        "np.pad(arr, [(0, diff)], 'constant')  then hard-clip [:n_z, :n_xy, :n_xy]",
        "Guarantees exact output shape (n_z, n_xy, n_xy)",
     ]),
    (1.30, C_ORANGE, 8, "KNOWN ~7-VOXEL ROW OFFSET",
     [
        "row_duke ~= j_mama  [~7-voxel translation offset — unknown DCE y-origin]",
        "Mask may appear slightly outside BreastDCEDL bbox — documented, NOT a bug",
     ]),
    (1.15, C_RED,    9, "OUTPUT: Aligned Binary Mask",
     [
        "torch.Tensor float32   shape: (n_z, n_xy, n_xy)   binary {0, 1}",
     ]),
    (1.30, C_PURPLE, 10, "FTV COMPUTATION",
     [
        "pe_pct = (S_early - S_pre) / S_pre.clamp(1.0) * 100",
        "ftv = tumor_mask & (pe_pct >= 70.0)   fallback: ftv = tumor_mask if empty",
     ]),
]

# Compute y positions top-down
TITLE_H = 1.35
total_h  = sum(s[0] for s in steps) + GAP * (len(steps) - 1)
y_cursor = FIG_H - TITLE_H - 0.15

box_positions = []
for h, col, num, title, lines in steps:
    cy = y_cursor - h / 2
    box_positions.append((cy, h))
    y_cursor -= (h + GAP)

# Draw arrows first (behind boxes)
for i in range(len(steps) - 1):
    cy_this, h_this = box_positions[i]
    cy_next, h_next = box_positions[i + 1]
    y_top = cy_this - h_this / 2 - 0.03
    y_bot = cy_next + h_next / 2 + 0.03
    vflow_arrow(ax, CX, y_top, y_bot)

# Draw boxes
for i, (h, col, num, title, lines) in enumerate(steps):
    cy, _ = box_positions[i]
    step_box(ax, CX, cy, BW, h, col, num, title, lines)

# ── Footer ─────────────────────────────────────────────────────────────────────
ax.text(CX, 0.28,
        "279 neo-adjuvant Duke patients with MAMA-MIA masks and pCR labels",
        ha="center", va="center", fontsize=8.5, color="#555555", zorder=6)

plt.tight_layout(pad=0.4)
out = "arch_duke_mask_nnsvg.png"
plt.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
plt.close()
print(f"Saved: {out}")
