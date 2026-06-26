"""
plot_arch_ispy.py
Layer-by-layer architecture diagram for the ISPY1/ISPY2 3D ResNet18 pipeline.

Generates: arch_ispy.png

Input  : (B, 4, 32, 64, 64)   Ch0=S_pre  Ch1=S_early  Ch2=S_late  Ch3=FTV mask
Encoder: MONAI 3D ResNet18  (MONAI resnet18, spatial_dims=3, n_input_channels=4)
Head   : Dropout → Linear(512→128) → ReLU → Dropout → Linear(128→1)
Loss   : Class-Balanced Focal Loss (trainer_v2) / BCEWithLogitsLoss (model.py)
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np

# ── Palette ────────────────────────────────────────────────────────────────
P = dict(
    inp     = "#1A6FA8",   # input  – dark blue
    pre     = "#1E8449",   # preprocess – dark green
    conv    = "#154360",   # conv layers – navy
    res     = "#1F618D",   # residual blocks – medium blue
    pool    = "#117A65",   # pooling – teal
    embed   = "#6C3483",   # embedding – purple
    head    = "#B7770D",   # head – amber
    out     = "#922B21",   # output – dark red
    loss    = "#784212",   # loss – brown-orange
    shape   = "#F8F9F9",   # shape tag bg
    sep     = "#839192",   # separator line
    txt     = "white",
    stxt    = "#D5D8DC",
)

FIG_W, FIG_H = 13, 26

def fig_ax():
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(0, FIG_W)
    ax.set_ylim(0, FIG_H)
    ax.axis("off")
    fig.patch.set_facecolor("#1C2833")
    ax.set_facecolor("#1C2833")
    return fig, ax


def box(ax, cx, cy, w, h, title, subtitle="", color=P["conv"],
        title_fs=9.5, sub_fs=7.8, alpha=1.0):
    r = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                       boxstyle="round,pad=0.12",
                       facecolor=color, edgecolor="#ECF0F1",
                       linewidth=1.4, zorder=3, alpha=alpha)
    ax.add_patch(r)
    ty = cy + (h * 0.14 if subtitle else 0)
    ax.text(cx, ty, title, ha="center", va="center",
            fontsize=title_fs, color=P["txt"], fontweight="bold",
            zorder=4, multialignment="center")
    if subtitle:
        ax.text(cx, cy - h * 0.28, subtitle, ha="center", va="center",
                fontsize=sub_fs, color=P["stxt"], zorder=4,
                multialignment="center", style="italic")


def shape_tag(ax, cx, cy, text):
    ax.text(cx, cy, text, ha="center", va="center", fontsize=7.2,
            color="#333", zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=P["shape"],
                      edgecolor="#AAA", linewidth=0.8))


def arrow(ax, x1, y1, x2, y2, label=""):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color="#ECF0F1",
                                lw=1.8, connectionstyle="arc3,rad=0"),
                zorder=2)
    if label:
        ax.text((x1 + x2) / 2 + 0.15, (y1 + y2) / 2, label,
                fontsize=7, color="#BDC3C7", va="center", zorder=5)


def hline(ax, y, x0=1.0, x1=12.0):
    ax.plot([x0, x1], [y, y], color=P["sep"], lw=0.8,
            linestyle="--", zorder=1, alpha=0.5)


def section_label(ax, y, text):
    ax.text(0.55, y, text, ha="left", va="center",
            fontsize=8, color="#85929E", fontstyle="italic", zorder=5)


# ── Build diagram ──────────────────────────────────────────────────────────
fig, ax = fig_ax()

CX = FIG_W / 2          # center x
BW = 9.2                # box width
BH = 0.82               # default box height

Y  = FIG_H - 0.9        # current y cursor (top → bottom)
DY = 1.05               # step between centres

# ── Title ──────────────────────────────────────────────────────────────────
ax.text(CX, Y, "3D ResNet18 — pCR Prediction Pipeline",
        ha="center", va="center", fontsize=14, color="white",
        fontweight="bold", zorder=5)
ax.text(CX, Y - 0.55, "ISPY1 / ISPY2   ·   4-channel 3D MRI input",
        ha="center", va="center", fontsize=10, color="#85929E", zorder=5)
Y -= 1.3

# ── 0. INPUT ───────────────────────────────────────────────────────────────
hline(ax, Y + 0.45)
section_label(ax, Y + 0.35, "0 · INPUT")
box(ax, CX, Y, BW, BH,
    "Input Volume",
    "Shape: (B, 4, 32, 64, 64)   [ B × Channels × Z × Y × X ]",
    color=P["inp"])

# Channel legend strip
strip_y = Y - 0.53
cols_ch = ["#2471A3", "#1ABC9C", "#148F77", "#884EA0"]
labels_ch = ["Ch 0  S_pre", "Ch 1  S_early", "Ch 2  S_late", "Ch 3  FTV mask"]
sw = BW / 4
for i, (c, lbl) in enumerate(zip(cols_ch, labels_ch)):
    cx_i = CX - BW / 2 + sw * i + sw / 2
    r = FancyBboxPatch((cx_i - sw/2 + 0.05, strip_y - 0.22),
                       sw - 0.1, 0.44,
                       boxstyle="round,pad=0.05",
                       facecolor=c, edgecolor="#ECF0F1",
                       linewidth=0.8, zorder=3)
    ax.add_patch(r)
    ax.text(cx_i, strip_y, lbl, ha="center", va="center",
            fontsize=7.5, color="white", fontweight="bold", zorder=4)

Y -= DY + 0.2
arrow(ax, CX, Y + 0.1, CX, Y - 0.15)

# ── 1. PREPROCESSING ───────────────────────────────────────────────────────
hline(ax, Y + 0.05)
section_label(ax, Y - 0.05, "1 · PREPROCESSING  (per patient, on CPU)")
Y -= 0.5

pre_steps = [
    ("NIfTI Load + Canonical Reorientation",
     "nib.as_closest_canonical()  →  RAS+ orientation  (ISPY only)\n"
     "Duke: raw nib.load, identity affine, NO reorientation"),
    ("Depth-First Axis Reorder",
     "argmin(shape) → axis 0   →   tensor (Z, Y, X)"),
    ("Resize  (channel-aware)",
     "Ch 0–2 DCE : F.interpolate(mode='trilinear', align_corners=False)\n"
     "Ch 3 mask  : F.interpolate(mode='nearest')   →  exact binary 0/1\n"
     "Target: roi_size = (32, 64, 64)"),
    ("Robust Z-Score Normalization",
     "Foreground = pre-contrast > 0  (breast tissue within crop)\n"
     "Clip [1%, 99%]  →  subtract median  /  IQR  (clamp ≥ 1e-8)\n"
     "Background zeroed.   Ch 3 (FTV mask) left untouched."),
    ("FTV Mask  (binary 0/1)",
     "pe_pct = (S_early − S_pre) / S_pre.clamp(1.0) × 100\n"
     "ftv = tumor_mask & (pe_pct ≥ 70%)    fallback → tumor_mask if empty\n"
     "After nearest-resize: (img[3] > 0.5).float()"),
]
for title, sub in pre_steps:
    box(ax, CX, Y, BW, 0.96, title, sub, color=P["pre"], title_fs=9, sub_fs=7.5)
    Y -= DY + 0.12
    arrow(ax, CX, Y + 0.55, CX, Y + 0.12)

shape_tag(ax, CX + BW / 2 + 0.8, Y + 0.85, "(B, 4, 32, 64, 64)")
Y -= 0.05

# ── 2. ENCODER ─────────────────────────────────────────────────────────────
hline(ax, Y + 0.2)
section_label(ax, Y + 0.1, "2 · MONAI 3D ResNet18 ENCODER")

encoder_layers = [
    ("Conv1  7×7×7   stride 2   BN → ReLU",     "(B, 64,  16, 32, 32)", P["conv"]),
    ("MaxPool  3×3×3   stride 2   pad 1",         "(B, 64,   8, 16, 16)", P["pool"]),
    ("Layer 1 — 2 × ResBlock  64ch   stride 1",   "(B, 64,   8, 16, 16)", P["res"]),
    ("Layer 2 — 2 × ResBlock  128ch  stride 2",   "(B, 128,  4,  8,  8)", P["res"]),
    ("Layer 3 — 2 × ResBlock  256ch  stride 2",   "(B, 256,  2,  4,  4)", P["res"]),
    ("Layer 4 — 2 × ResBlock  512ch  stride 2",   "(B, 512,  1,  2,  2)", P["res"]),
    ("Global Average Pool  1×1×1",                 "(B, 512)",             P["pool"]),
    ("encoder.fc  →  nn.Identity()",              "(B, 512)  [no change]", P["conv"]),
]
Y -= 0.45
for title, shp, color in encoder_layers:
    box(ax, CX, Y, BW, 0.62, title, color=color, title_fs=9)
    shape_tag(ax, CX + BW / 2 + 0.95, Y, shp)
    Y -= 0.82
    arrow(ax, CX, Y + 0.42, CX, Y + 0.12)

# ResBlock legend
ax.text(CX - BW / 2, Y + 0.7,
        "ResBlock = Conv3D → BN → ReLU → Conv3D → BN → skip-add → ReLU",
        fontsize=7, color="#85929E", va="center", zorder=5, style="italic")

# ── 3. EMBEDDING ───────────────────────────────────────────────────────────
hline(ax, Y + 0.05)
section_label(ax, Y - 0.05, "3 · EMBEDDING  (penultimate representation)")
Y -= 0.4
box(ax, CX, Y, BW, 0.7,
    "512-d Embedding",
    "emb = encoder(x)   shape: (B, 512)\n"
    "emb.detach()  →  returned for downstream analysis / linear probe",
    color=P["embed"])
shape_tag(ax, CX + BW / 2 + 0.95, Y, "(B, 512)")
Y -= DY
arrow(ax, CX, Y + 0.42, CX, Y + 0.12)

# ── 4. CLASSIFIER HEAD ─────────────────────────────────────────────────────
hline(ax, Y + 0.05)
section_label(ax, Y - 0.05, "4 · CLASSIFIER HEAD")
Y -= 0.4

head_layers = [
    ("Dropout   p = 0.5",          "(B, 512)"),
    ("Linear   512 → 128",         "(B, 128)"),
    ("ReLU   (inplace=True)",       "(B, 128)"),
    ("Dropout   p = 0.5",          "(B, 128)"),
    ("Linear   128 → 1",           "(B, 1)"),
]
for title, shp in head_layers:
    box(ax, CX, Y, BW, 0.6, title, color=P["head"], title_fs=9)
    shape_tag(ax, CX + BW / 2 + 0.95, Y, shp)
    Y -= 0.8
    arrow(ax, CX, Y + 0.42, CX, Y + 0.12)

# ── 5. OUTPUT ──────────────────────────────────────────────────────────────
hline(ax, Y + 0.05)
section_label(ax, Y - 0.05, "5 · OUTPUT")
Y -= 0.4
box(ax, CX, Y, BW, 0.65,
    "Raw Logit  →  squeeze(1)  →  (B,)",
    "prob = torch.sigmoid(logit)   [applied outside model for inference]",
    color=P["out"])
shape_tag(ax, CX + BW / 2 + 0.95, Y, "(B, 1) → (B,)")
Y -= DY
arrow(ax, CX, Y + 0.42, CX, Y + 0.12)

# ── 6. LOSS ────────────────────────────────────────────────────────────────
hline(ax, Y + 0.05)
section_label(ax, Y - 0.05, "6 · LOSS FUNCTION")
Y -= 0.4
box(ax, CX, Y, BW, 1.0,
    "Class-Balanced Focal Loss   (trainer_v2.py)",
    "α_c = 2 × (1/E_c) / Σ(1/E_j)   where E_n = (1−β^n)/(1−β),  β=0.9999\n"
    "loss = α_c × (1 − p_t)^γ × BCE    γ=2.0   label_smooth=0.05\n"
    "BalancedSampler: oversamples pCR+ to equalise class counts per epoch\n"
    "model.get_loss_fn(): BCEWithLogitsLoss(pos_weight=n_neg/n_pos)  [alt]",
    color=P["loss"], title_fs=9.5)
Y -= 0.35

# ── Footer ─────────────────────────────────────────────────────────────────
ax.text(CX, 0.35,
        "ISPY1: 172 patients  ·  ISPY2: 387 patients  ·  5-fold stratified CV  "
        "·  roi_size (32, 64, 64)  ·  n_input_channels = 4",
        ha="center", va="center", fontsize=7.5, color="#85929E", zorder=5)

plt.tight_layout(pad=0.2)
out = "arch_ispy.png"
plt.savefig(out, dpi=160, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print(f"Saved: {out}")
