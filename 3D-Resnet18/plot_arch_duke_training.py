"""
plot_arch_duke_training.py
Duke Diagram 2 — Full Training Pipeline (Raw DCE → ResNet18 → pCR logit).

Shows every step from raw NIfTI to loss function, Duke-specific.
Key differences from ISPY:
  • Raw load (no canonical reorientation)
  • MAMA-MIA mask alignment (see Diagram 1)
  • 4-channel stack: (S_pre, S_early, S_late, FTV) — same head as ISPY

Generates: arch_duke_training.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

P = dict(
    bg      = "#17202A",
    inp     = "#1A6FA8",
    raw     = "#117A65",
    mask    = "#6C3483",
    ftv     = "#7D6608",
    stack   = "#1A5276",
    resize  = "#154360",
    norm    = "#1E8449",
    encoder = "#1F618D",
    res     = "#2471A3",
    pool    = "#117A65",
    embed   = "#6C3483",
    head    = "#B7770D",
    out     = "#922B21",
    loss    = "#784212",
    txt     = "white",
    stxt    = "#D5D8DC",
    sep     = "#566573",
    tag     = "#F2F3F4",
)

FIG_W, FIG_H = 13, 34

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


def shape_tag(ax, cx, cy, text):
    ax.text(cx, cy, text, ha="center", va="center", fontsize=7.2,
            color="#222", zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=P["tag"],
                      edgecolor="#AAA", linewidth=0.8))


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color="#ECF0F1",
                                lw=1.8, connectionstyle="arc3,rad=0"),
                zorder=2)


def hline(ax, y, x0=0.7, x1=12.3):
    ax.plot([x0, x1], [y, y], color=P["sep"], lw=0.7,
            linestyle="--", zorder=1, alpha=0.45)


def sec(ax, y, text):
    ax.text(0.55, y, text, ha="left", va="center",
            fontsize=8, color="#85929E", fontstyle="italic", zorder=5)


# ──────────────────────────────────────────────────────────────────────────
fig, ax = fig_ax()
CX = FIG_W / 2
BW = 9.6
BH = 0.82
Y  = FIG_H - 0.85
DY = 1.05

# Title
ax.text(CX, Y, "Duke Pipeline — Diagram 2",
        ha="center", va="center", fontsize=15, color="white",
        fontweight="bold", zorder=5)
ax.text(CX, Y - 0.55,
        "Full Training Pipeline  ·  dataset_duke.py  →  trainer_v2.py",
        ha="center", va="center", fontsize=10, color="#85929E", zorder=5)
Y -= 1.3

# ── 0. INPUT ──────────────────────────────────────────────────────────────
hline(ax, Y + 0.45)
sec(ax, Y + 0.35, "0 · DATA SOURCE")
box(ax, CX, Y, BW, BH,
    "Duke Min-Crop DCE  +  MAMA-MIA Mask  +  Min-Crop Metadata",
    "{pid}_duke_dce_aqc_{idx}.nii.gz  in  crop_min_dce/\n"
    "DUKE_{num}.nii.gz  in  MAMA_MIA_ALL_Tumor_Segmentations/\n"
    "279 neo-adjuvant patients with pCR labels",
    color=P["inp"])
Y -= DY + 0.05
arrow(ax, CX, Y + 0.38, CX, Y + 0.1)

# ── 1. RAW NIFTI LOAD ─────────────────────────────────────────────────────
hline(ax, Y + 0.07)
sec(ax, Y - 0.03, "1 · RAW NIfTI LOAD  (Duke: NO canonical reorientation)")
Y -= 0.42
box(ax, CX, Y, BW, 0.82,
    "_load_dce_raw()  —  nib.load + get_fdata(float32)",
    "Identity affine — Duke DCE was saved with identity orientation\n"
    "Raw axis order (n_z, n_xy, n_xy)  →  torch.Tensor directly\n"
    "ISPY contrast: as_closest_canonical() → RAS+ is NOT applied here",
    color=P["raw"])
shape_tag(ax, CX + BW / 2 + 0.95, Y, "(n_z, n_xy, n_xy)")
Y -= DY
arrow(ax, CX, Y + 0.42, CX, Y + 0.12)

# ── 2. MAMA-MIA ALIGNMENT ─────────────────────────────────────────────────
hline(ax, Y + 0.08)
sec(ax, Y - 0.02, "2 · MAMA-MIA MASK ALIGNMENT  (see Diagram 1 for full detail)")
Y -= 0.42
box(ax, CX, Y, BW, 0.96,
    "_load_mama_mia_mask()  →  aligned binary tumor mask",
    "1. Read affine diagonal  2. Flip i if aff[0,0]<0  3. Flip k if aff[2,2]<0\n"
    "4. Transpose (n_xy,n_xy,n_z) → (n_z,n_xy,n_xy)  via permutation search\n"
    "5. Crop using (org − min_crop) offsets from two metadata CSVs\n"
    "6. Zero-pad + hard-clip to exact (n_z, n_xy, n_xy)",
    color=P["mask"])
shape_tag(ax, CX + BW / 2 + 0.95, Y, "(n_z, n_xy, n_xy)")
Y -= DY + 0.05
arrow(ax, CX, Y + 0.45, CX, Y + 0.12)

# ── 3. FTV COMPUTATION ────────────────────────────────────────────────────
hline(ax, Y + 0.08)
sec(ax, Y - 0.02, "3 · FTV MASK COMPUTATION")
Y -= 0.42
box(ax, CX, Y, BW, 0.82,
    "Functional Tumor Volume  →  binary mask",
    "tumor_mask = aligned_mask > 0.5\n"
    "pe_pct = (S_early − S_pre) / S_pre.clamp(min=1.0) × 100.0\n"
    "ftv    = tumor_mask & (pe_pct ≥ 70.0)    fallback: ftv = tumor_mask",
    color=P["ftv"])
shape_tag(ax, CX + BW / 2 + 0.95, Y, "(n_z, n_xy, n_xy) bool")
Y -= DY
arrow(ax, CX, Y + 0.42, CX, Y + 0.12)

# ── 4. STACK ──────────────────────────────────────────────────────────────
hline(ax, Y + 0.08)
sec(ax, Y - 0.02, "4 · 4-CHANNEL STACK")
Y -= 0.42

# 4 channel strip
strip_y = Y
cols_ch = ["#2471A3", "#1ABC9C", "#148F77", "#884EA0"]
labels_ch = ["Ch 0  S_pre", "Ch 1  S_early", "Ch 2  S_late", "Ch 3  FTV mask"]
sw = BW / 4
for i, (c, lbl) in enumerate(zip(cols_ch, labels_ch)):
    cx_i = CX - BW / 2 + sw * i + sw / 2
    r = FancyBboxPatch((cx_i - sw / 2 + 0.06, strip_y - 0.26),
                       sw - 0.12, 0.52,
                       boxstyle="round,pad=0.06",
                       facecolor=c, edgecolor="#ECF0F1",
                       linewidth=0.9, zorder=3)
    ax.add_patch(r)
    ax.text(cx_i, strip_y, lbl, ha="center", va="center",
            fontsize=7.8, color="white", fontweight="bold", zorder=4)

ax.text(CX, strip_y - 0.45,
        "torch.stack([S_pre, S_early, S_late, ftv_mask.float()], dim=0)",
        ha="center", va="center", fontsize=8, color="#D5D8DC", zorder=5)
shape_tag(ax, CX + BW / 2 + 0.95, strip_y, "(4, n_z, n_xy, n_xy)")
Y -= 0.88
arrow(ax, CX, Y + 0.42, CX, Y + 0.12)

# ── 5. RESIZE ─────────────────────────────────────────────────────────────
hline(ax, Y + 0.08)
sec(ax, Y - 0.02, "5 · CHANNEL-AWARE RESIZE")
Y -= 0.42
box(ax, CX, Y, BW, 0.82,
    "_resize_volume()  —  channel-aware interpolation",
    "Ch 0–2  DCE :  F.interpolate(mode='trilinear', align_corners=False)\n"
    "Ch 3  mask  :  F.interpolate(mode='nearest')   →  exact binary 0/1\n"
    "Target roi_size = (32, 64, 64)  [ Z, Y, X ]",
    color=P["resize"])
shape_tag(ax, CX + BW / 2 + 0.95, Y, "(4, 32, 64, 64)")
Y -= DY
arrow(ax, CX, Y + 0.42, CX, Y + 0.12)

# ── 6. BINARISE MASK ──────────────────────────────────────────────────────
hline(ax, Y + 0.08)
sec(ax, Y - 0.02, "6 · BINARISE MASK AFTER RESIZE")
Y -= 0.42
box(ax, CX, Y, BW, 0.62,
    "img[3] = (img[3] > 0.5).float()    →   ensure exact {0, 1} after nearest interp",
    color=P["resize"], title_fs=9)
shape_tag(ax, CX + BW / 2 + 0.95, Y, "(4, 32, 64, 64)")
Y -= DY
arrow(ax, CX, Y + 0.38, CX, Y + 0.1)

# ── 7. NORMALIZATION ──────────────────────────────────────────────────────
hline(ax, Y + 0.07)
sec(ax, Y - 0.03, "7 · PER-PATIENT ROBUST Z-SCORE  (Ch 0–2 only)")
Y -= 0.42
box(ax, CX, Y, BW, 0.88,
    "_normalize_patient()  —  per-patient, computed on Ch 0 foreground",
    "Foreground = pre-contrast (Ch 0) > 0  (breast tissue voxels)\n"
    "Pool Ch 0+Ch 1+Ch 2 foreground → clip [1%, 99%] → subtract median / IQR\n"
    "Background set to 0.  Ch 3 (FTV mask) left untouched as binary {0, 1}",
    color=P["norm"])
shape_tag(ax, CX + BW / 2 + 0.95, Y, "(4, 32, 64, 64) — normalised")
Y -= DY
arrow(ax, CX, Y + 0.42, CX, Y + 0.12)

# ── 8. VALIDATE ───────────────────────────────────────────────────────────
hline(ax, Y + 0.08)
sec(ax, Y - 0.02, "8 · HARD VALIDATION  (_validate_volume)")
Y -= 0.42
box(ax, CX, Y, BW, 0.78,
    "Assert: ndim=4, C=4, spatial shape=(32,64,64), mask binary, no NaN/Inf",
    "Raises AssertionError immediately — never trains on corrupt data\n"
    "Checked after every transform chain before yielding to DataLoader",
    color="#1B4F72", title_fs=9)
Y -= DY
arrow(ax, CX, Y + 0.42, CX, Y + 0.12)

# ── 9. ENCODER ────────────────────────────────────────────────────────────
hline(ax, Y + 0.08)
sec(ax, Y - 0.02, "9 · MONAI 3D ResNet18 ENCODER  (n_input_channels=4)")

encoder_layers = [
    ("Conv1  7×7×7   stride 2   BN → ReLU",    "(B, 64,  16, 32, 32)", P["encoder"]),
    ("MaxPool  3×3×3   stride 2   pad 1",        "(B, 64,   8, 16, 16)", P["pool"]),
    ("Layer 1 — 2× ResBlock  64ch   stride 1",  "(B, 64,   8, 16, 16)", P["res"]),
    ("Layer 2 — 2× ResBlock  128ch  stride 2",  "(B, 128,  4,  8,  8)", P["res"]),
    ("Layer 3 — 2× ResBlock  256ch  stride 2",  "(B, 256,  2,  4,  4)", P["res"]),
    ("Layer 4 — 2× ResBlock  512ch  stride 2",  "(B, 512,  1,  2,  2)", P["res"]),
    ("Global Average Pool  1×1×1",               "(B, 512)",             P["pool"]),
    ("encoder.fc  →  nn.Identity()",            "(B, 512)",             P["encoder"]),
]
Y -= 0.42
for title, shp, color in encoder_layers:
    box(ax, CX, Y, BW, 0.58, title, color=color, title_fs=9)
    shape_tag(ax, CX + BW / 2 + 0.95, Y, shp)
    Y -= 0.76
    arrow(ax, CX, Y + 0.38, CX, Y + 0.1)

ax.text(CX - BW / 2, Y + 0.6,
        "ResBlock = Conv3D(3³) → BN → ReLU → Conv3D(3³) → BN  +  skip → ReLU",
        fontsize=7, color="#85929E", va="center", zorder=5, style="italic")

# ── 10. EMBEDDING ─────────────────────────────────────────────────────────
hline(ax, Y + 0.08)
sec(ax, Y - 0.02, "10 · EMBEDDING  (B, 512)")
Y -= 0.42
box(ax, CX, Y, BW, 0.68,
    "512-d Embedding  (penultimate representation)",
    "emb = encoder(x)   →   emb.detach()  returned for analysis / linear probe",
    color=P["embed"])
shape_tag(ax, CX + BW / 2 + 0.95, Y, "(B, 512)")
Y -= DY
arrow(ax, CX, Y + 0.42, CX, Y + 0.12)

# ── 11. HEAD ──────────────────────────────────────────────────────────────
hline(ax, Y + 0.08)
sec(ax, Y - 0.02, "11 · CLASSIFIER HEAD")
Y -= 0.42
head_layers = [
    ("Dropout   p = 0.5",     "(B, 512)"),
    ("Linear   512 → 128",    "(B, 128)"),
    ("ReLU   (inplace=True)", "(B, 128)"),
    ("Dropout   p = 0.5",     "(B, 128)"),
    ("Linear   128 → 1",      "(B, 1)"),
]
for title, shp in head_layers:
    box(ax, CX, Y, BW, 0.56, title, color=P["head"], title_fs=9)
    shape_tag(ax, CX + BW / 2 + 0.95, Y, shp)
    Y -= 0.74
    arrow(ax, CX, Y + 0.38, CX, Y + 0.1)

# ── 12. LOGIT ─────────────────────────────────────────────────────────────
hline(ax, Y + 0.08)
sec(ax, Y - 0.02, "12 · OUTPUT")
Y -= 0.42
box(ax, CX, Y, BW, 0.62,
    "Logit  →  squeeze(1)  →  (B,)    prob = sigmoid(logit)  [outside model]",
    color=P["out"])
shape_tag(ax, CX + BW / 2 + 0.95, Y, "(B, 1) → (B,)")
Y -= DY
arrow(ax, CX, Y + 0.38, CX, Y + 0.1)

# ── 13. LOSS ──────────────────────────────────────────────────────────────
hline(ax, Y + 0.07)
sec(ax, Y - 0.03, "13 · LOSS + TRAINING STRATEGY")
Y -= 0.42
box(ax, CX, Y, BW, 1.05,
    "Class-Balanced Focal Loss  (trainer_v2.ClassBalancedFocalLoss)",
    "α_c = 2×(1/E_c)/Σ(1/E_j),  E_n=(1−β^n)/(1−β),  β=0.9999,  γ=2.0\n"
    "label_smoothing=0.05  ·  BalancedSampler: oversample pCR+ each epoch\n"
    "GradAccum=4 (eff. BS=32)  ·  GradClip=1.0  ·  TTA: 8× flip ensemble\n"
    "LinearWarmup(3ep) → CosineAnneal  ·  5-fold stratified CV",
    color=P["loss"])

# ── Footer ────────────────────────────────────────────────────────────────
ax.text(CX, 0.38,
        "Duke: 279 neo-adjuvant patients  ·  roi_size=(32,64,64)  ·  "
        "n_input_channels=4  ·  epochs=100  ·  patience=20  ·  dropout=0.5",
        ha="center", va="center", fontsize=7.5, color="#85929E", zorder=5)

plt.tight_layout(pad=0.2)
out = "arch_duke_training.png"
plt.savefig(out, dpi=160, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print(f"Saved: {out}")
