"""
plot_arch_ispy_nnsvg.py
NN-SVG-style architecture diagram for the ISPY1/ISPY2 3D ResNet18 pipeline.

Generates: arch_ispy_nnsvg.png

White background, 3D cuboid feature-map blocks, color scheme matching baseline.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np

# ── Palette (NN-SVG baseline) ───────────────────────────────────────────────
C_BLUE   = "#4A90D9"   # Input / Linear layers
C_GREEN  = "#5BA85B"   # Encoder layers (ResNet18)
C_PURPLE = "#8E6BB5"   # Embedding
C_ORANGE = "#E8943A"   # Dropout / Activation (ReLU)
C_RED    = "#E87070"   # Output logit
C_GOLD   = "#D4A017"   # Loss function
C_GRAY   = "#AAAAAA"   # dashed "outside model" boxes

FIG_W, FIG_H = 24, 13

MAX_H = 3.2   # max visual block height (inches)
MAX_D = 0.9   # max visual block depth (inches)
FW    = 0.38  # front-face width (thin NN-SVG slice)


# ── Color helpers ────────────────────────────────────────────────────────────
def _hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))

def _rgb_to_hex(r, g, b):
    return "#{:02X}{:02X}{:02X}".format(
        int(np.clip(r, 0, 1) * 255),
        int(np.clip(g, 0, 1) * 255),
        int(np.clip(b, 0, 1) * 255))

def lighten(hex_color, amount=0.25):
    r, g, b = _hex_to_rgb(hex_color)
    return _rgb_to_hex(r + amount, g + amount, b + amount)

def darken(hex_color, amount=0.25):
    r, g, b = _hex_to_rgb(hex_color)
    return _rgb_to_hex(r - amount, g - amount, b - amount)


# ── Visual sizing from layer dimensions ──────────────────────────────────────
def vis_height(H, W):
    import math
    raw = MAX_H * math.log2(H * W + 1) / math.log2(64 * 64 + 1)
    return float(np.clip(raw, 0.35, MAX_H))

def vis_depth(C):
    import math
    raw = MAX_D * math.log2(C) / math.log2(512)
    return float(np.clip(raw, 0.2, MAX_D))


# ── 3D cuboid block ───────────────────────────────────────────────────────────
def draw_3d_block(ax, cx, cy, fw, fh, depth, color, zorder=3):
    """Draw a 3D cuboid: front face + top face + right face."""
    dx = depth * 0.55
    dy = depth * 0.32

    # Front face (rectangle)
    front = mpatches.FancyBboxPatch(
        (cx - fw / 2, cy - fh / 2), fw, fh,
        boxstyle="square,pad=0",
        facecolor=color, edgecolor="black",
        linewidth=0.9, zorder=zorder
    )
    ax.add_patch(front)

    # Top face (parallelogram)
    top_pts = np.array([
        [cx - fw / 2,       cy + fh / 2],
        [cx - fw / 2 + dx,  cy + fh / 2 + dy],
        [cx + fw / 2 + dx,  cy + fh / 2 + dy],
        [cx + fw / 2,        cy + fh / 2],
    ])
    top = Polygon(top_pts, closed=True,
                  facecolor=lighten(color, 0.25),
                  edgecolor="black", linewidth=0.9, zorder=zorder)
    ax.add_patch(top)

    # Right face (parallelogram)
    right_pts = np.array([
        [cx + fw / 2,        cy - fh / 2],
        [cx + fw / 2 + dx,   cy - fh / 2 + dy],
        [cx + fw / 2 + dx,   cy + fh / 2 + dy],
        [cx + fw / 2,        cy + fh / 2],
    ])
    right = Polygon(right_pts, closed=True,
                    facecolor=darken(color, 0.25),
                    edgecolor="black", linewidth=0.9, zorder=zorder)
    ax.add_patch(right)

    return dx, dy   # return offsets for arrow placement


# ── Encoder block with labels ─────────────────────────────────────────────────
def encoder_block(ax, cx, cy, C, H, W, color, label_top, label_bot, fs=7.2):
    fh = vis_height(H, W)
    d  = vis_depth(C)
    dx, dy = draw_3d_block(ax, cx, cy, FW, fh, d, color)

    # Label above
    ax.text(cx + dx / 2, cy + fh / 2 + dy + 0.10,
            label_top, ha="center", va="bottom",
            fontsize=fs, color="black", fontweight="bold", zorder=6,
            rotation=0)
    # Label below
    ax.text(cx + dx / 2, cy - fh / 2 - 0.10,
            label_bot, ha="center", va="top",
            fontsize=5.8, color="#333333", zorder=6)

    # right-edge x (for arrows)
    right_x = cx + FW / 2 + dx
    return right_x, fh, d, dx, dy


# ── Head (FancyBboxPatch) block ────────────────────────────────────────────────
def head_block(ax, cx, cy, w, h, color, label_main, label_shape, fs=8.5):
    r = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                       boxstyle="round,pad=0.08",
                       facecolor=color, edgecolor="black",
                       linewidth=1.0, zorder=4)
    ax.add_patch(r)
    ax.text(cx - 0.1, cy, label_main, ha="center", va="center",
            fontsize=fs, color="white", fontweight="bold", zorder=5)
    ax.text(cx + w / 2 + 0.55, cy, label_shape, ha="center", va="center",
            fontsize=6.5, color="#333333", zorder=5,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#F5F5F5",
                      edgecolor="#999999", linewidth=0.6))


# ────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, FIG_H)
ax.axis("off")
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

# ── Title ────────────────────────────────────────────────────────────────────
ax.text(FIG_W / 2, FIG_H - 0.35,
        "3D ResNet18 — ISPY1 / ISPY2   pCR Prediction Architecture",
        ha="center", va="top", fontsize=14, color="black",
        fontweight="bold", zorder=6)
ax.text(FIG_W / 2, FIG_H - 0.75,
        "n_input_channels=4  ·  roi_size=(32,64,64)  ·  ISPY1: 172 pts  ·  ISPY2: 387 pts",
        ha="center", va="top", fontsize=9, color="#555555", zorder=6)

# ── Encoder row layout ────────────────────────────────────────────────────────
# Layer specs: (label_top, label_bot, C, H, W, color)
ENCODER_Y = FIG_H / 2 + 0.3   # vertical center for encoder row

enc_specs = [
    # (label_top, label_bot, C, H, W, color)
    ("Conv1\n7x7x7 s2",   "(B,64,16,32,32)",  64,  32, 32, C_GREEN),
    ("MaxPool\n3x3x3 s2",  "(B,64,8,16,16)",   64,  16, 16, C_GREEN),
    ("Layer1\nx2 64ch",    "(B,64,8,16,16)",    64,  16, 16, C_GREEN),
    ("Layer2\nx2 128ch",   "(B,128,4,8,8)",    128,   8,  8, C_GREEN),
    ("Layer3\nx2 256ch",   "(B,256,2,4,4)",    256,   4,  4, C_GREEN),
    ("Layer4\nx2 512ch",   "(B,512,1,2,2)",    512,   2,  2, C_GREEN),
    ("GAP\n1x1x1",         "(B,512)",           512,   1,  1, C_GREEN),
]

# Pre-calculate positions
# Input block on the far left
INPUT_X = 1.2
ENC_START_X = 2.6    # start of first encoder block
ENC_GAP = 0.25        # gap between block right edges

# Compute cumulative x positions
block_xs = []
block_fhs = []
block_ds  = []
block_dxs = []
x_cursor = ENC_START_X
for (lt, lb, C, H, W, col) in enc_specs:
    fh = vis_height(H, W)
    d  = vis_depth(C)
    dx = d * 0.55
    cx = x_cursor + FW / 2
    block_xs.append(cx)
    block_fhs.append(fh)
    block_ds.append(d)
    block_dxs.append(dx)
    x_cursor = cx + FW / 2 + dx + ENC_GAP

GAP_block_right = block_xs[-1] + FW / 2 + block_dxs[-1]

# ── Draw INPUT block (multi-channel strips) ──────────────────────────────────
inp_w = 1.05
inp_h = vis_height(64, 64)
inp_cx = INPUT_X + inp_w / 2
inp_cy = ENCODER_Y

# outer blue border
r_inp = FancyBboxPatch((inp_cx - inp_w / 2, inp_cy - inp_h / 2),
                       inp_w, inp_h,
                       boxstyle="square,pad=0",
                       facecolor=C_BLUE, edgecolor="black",
                       linewidth=1.0, zorder=3)
ax.add_patch(r_inp)

# 4 channel strips inside input block
ch_colors = ["#2E6DA4", "#3A8FA8", "#2E8B6A", "#7B5EA7"]
ch_labels = ["Ch0\nS_pre", "Ch1\nS_early", "Ch2\nS_late", "Ch3\nFTV"]
strip_w = inp_w / 4
for i, (cc, cl) in enumerate(zip(ch_colors, ch_labels)):
    sx = inp_cx - inp_w / 2 + strip_w * i
    sr = mpatches.Rectangle((sx, inp_cy - inp_h / 2),
                             strip_w, inp_h,
                             facecolor=cc, edgecolor="black",
                             linewidth=0.4, zorder=4)
    ax.add_patch(sr)
    ax.text(sx + strip_w / 2, inp_cy, cl,
            ha="center", va="center", fontsize=5.2,
            color="white", fontweight="bold", zorder=5)

ax.text(inp_cx, inp_cy + inp_h / 2 + 0.12,
        "1. INPUT", ha="center", va="bottom",
        fontsize=7.5, color="black", fontweight="bold", zorder=6)
ax.text(inp_cx, inp_cy - inp_h / 2 - 0.10,
        "(B, 4, 32, 64, 64)", ha="center", va="top",
        fontsize=5.8, color="#333333", zorder=6)

# ── Arrow from input to first encoder block ──────────────────────────────────
ax.annotate("", xy=(ENC_START_X, ENCODER_Y),
            xytext=(inp_cx + inp_w / 2, ENCODER_Y),
            arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
            zorder=5)

# ── Draw encoder blocks ───────────────────────────────────────────────────────
enc_right_edges = []
for i, (lt, lb, C, H, W, col) in enumerate(enc_specs):
    cx = block_xs[i]
    fh = block_fhs[i]
    d  = block_ds[i]
    dx = block_dxs[i]
    draw_3d_block(ax, cx, ENCODER_Y, FW, fh, d, col)

    # labels
    ax.text(cx + dx / 2, ENCODER_Y + fh / 2 + d * 0.32 + 0.10,
            lt, ha="center", va="bottom",
            fontsize=6.8, color="black", fontweight="bold", zorder=6)
    ax.text(cx + dx / 2, ENCODER_Y - fh / 2 - 0.10,
            lb, ha="center", va="top",
            fontsize=5.6, color="#333333", zorder=6)

    right_x = cx + FW / 2 + dx
    enc_right_edges.append(right_x)

    # Arrow to next block (except last)
    if i < len(enc_specs) - 1:
        next_left = block_xs[i + 1] - FW / 2
        ax.annotate("", xy=(next_left, ENCODER_Y),
                    xytext=(right_x, ENCODER_Y),
                    arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
                    zorder=5)

# ── Encoder dashed border box ─────────────────────────────────────────────────
enc_all_left  = block_xs[0] - FW / 2 - 0.15
enc_all_right = enc_right_edges[-1] + 0.15
enc_top       = ENCODER_Y + max(block_fhs) / 2 + max(b * 0.32 for b in block_ds) + 0.45
enc_bot       = ENCODER_Y - max(block_fhs) / 2 - 0.55
enc_box = FancyBboxPatch((enc_all_left, enc_bot),
                         enc_all_right - enc_all_left, enc_top - enc_bot,
                         boxstyle="round,pad=0.1",
                         facecolor="none", edgecolor=C_GREEN,
                         linewidth=1.5, linestyle="dashed", zorder=2)
ax.add_patch(enc_box)
ax.text((enc_all_left + enc_all_right) / 2, enc_top + 0.08,
        "2. MONAI 3D ResNet18 ENCODER",
        ha="center", va="bottom", fontsize=8.5,
        color=C_GREEN, fontweight="bold", zorder=6)

# ── GAP -> Embedding annotation ───────────────────────────────────────────────
emb_x = enc_right_edges[-1] + 0.65
emb_cx = emb_x + 0.22
emb_cy = ENCODER_Y
emb_h = vis_height(1, 1)
emb_d = vis_depth(512)

ax.annotate("", xy=(emb_x, ENCODER_Y),
            xytext=(enc_right_edges[-1], ENCODER_Y),
            arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
            zorder=5)
ax.text((enc_right_edges[-1] + emb_x) / 2, ENCODER_Y + 0.18,
        "encoder.fc\n-> nn.Identity()",
        ha="center", va="bottom", fontsize=5.8, color="#555555", zorder=6)

# ── Embedding block ───────────────────────────────────────────────────────────
draw_3d_block(ax, emb_cx, emb_cy, FW + 0.12, max(emb_h, 1.0), emb_d, C_PURPLE)
emb_dx = emb_d * 0.55
emb_fh = max(emb_h, 1.0)
ax.text(emb_cx + emb_dx / 2, emb_cy + emb_fh / 2 + emb_d * 0.32 + 0.10,
        "512-d\nEmbedding",
        ha="center", va="bottom", fontsize=7.0,
        color="black", fontweight="bold", zorder=6)
ax.text(emb_cx + emb_dx / 2, emb_cy - emb_fh / 2 - 0.10,
        "(B, 512)",
        ha="center", va="top", fontsize=5.8, color="#333333", zorder=6)

emb_right_x = emb_cx + (FW + 0.12) / 2 + emb_dx

# Embedding dashed purple border box
emb_box = FancyBboxPatch(
    (emb_cx - (FW + 0.12) / 2 - 0.18,
     emb_cy - emb_fh / 2 - 0.28),
    (FW + 0.12) + emb_dx + 0.36,
    emb_fh + emb_d * 0.32 + 0.56,
    boxstyle="round,pad=0.1",
    facecolor="none", edgecolor=C_PURPLE,
    linewidth=1.5, linestyle="dashed", zorder=2)
ax.add_patch(emb_box)
ax.text(emb_cx + emb_dx / 2, emb_cy + emb_fh / 2 + emb_d * 0.32 + 0.45,
        "3. EMBEDDING",
        ha="center", va="bottom", fontsize=8.0,
        color=C_PURPLE, fontweight="bold", zorder=6)

# ── HEAD (vertical, right side) ───────────────────────────────────────────────
HEAD_X = emb_right_x + 1.6
HEAD_W = 2.8
HEAD_H = 0.55
HEAD_DY = 0.78

head_items = [
    (C_ORANGE, "Dropout(0.5)",    "(B, 512)"),
    (C_BLUE,   "Linear 512->128", "(B, 128)"),
    (C_ORANGE, "ReLU",            "(B, 128)"),
    (C_ORANGE, "Dropout(0.5)",    "(B, 128)"),
    (C_BLUE,   "Linear 128->1",   "(B, 1)"),
    (C_RED,    "Raw Logit",        "(B, 1)"),
]

# Top of head starts near ENCODER_Y + some offset
HEAD_TOP_Y = ENCODER_Y + (len(head_items) - 1) * HEAD_DY / 2.0

# Arrow from embedding to head entry
head_entry_y = HEAD_TOP_Y
ax.annotate("", xy=(HEAD_X - HEAD_W / 2, head_entry_y),
            xytext=(emb_right_x, ENCODER_Y),
            arrowprops=dict(arrowstyle="->", color="black", lw=1.2,
                            connectionstyle="arc3,rad=-0.15"),
            zorder=5)

for i, (col, lbl, shp) in enumerate(head_items):
    hy = HEAD_TOP_Y - i * HEAD_DY
    head_block(ax, HEAD_X, hy, HEAD_W, HEAD_H, col, lbl, shp)
    if i < len(head_items) - 1:
        ax.annotate("", xy=(HEAD_X, hy - HEAD_H / 2 - (HEAD_DY - HEAD_H) + 0.04),
                    xytext=(HEAD_X, hy - HEAD_H / 2),
                    arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
                    zorder=5)

# ── Bottom annotation boxes ────────────────────────────────────────────────────
BOT_Y = enc_bot - 1.55
box_w = 8.2
box_h = 1.1
lbox_cx = FIG_W / 2 - box_w / 2 - 0.3
rbox_cx = FIG_W / 2 + box_w / 2 + 0.3

# Gold loss box
loss_r = FancyBboxPatch((lbox_cx - box_w / 2, BOT_Y - box_h / 2),
                         box_w, box_h,
                         boxstyle="round,pad=0.12",
                         facecolor="#FFF8E7", edgecolor=C_GOLD,
                         linewidth=1.5, linestyle="dashed", zorder=3)
ax.add_patch(loss_r)
ax.text(lbox_cx, BOT_Y + 0.18,
        "LOSS FUNCTION",
        ha="center", va="center", fontsize=8.5,
        color=C_GOLD, fontweight="bold", zorder=4)
ax.text(lbox_cx, BOT_Y - 0.12,
        "BCEWithLogitsLoss(pos_weight=n_neg/n_pos)",
        ha="center", va="center", fontsize=7.2, color="#555", zorder=4)
ax.text(lbox_cx, BOT_Y - 0.38,
        "Class-Balanced Focal Loss (trainer_v2)",
        ha="center", va="center", fontsize=7.2, color="#555", zorder=4)

# Purple embedding output box
emb_r = FancyBboxPatch((rbox_cx - box_w / 2, BOT_Y - box_h / 2),
                        box_w, box_h,
                        boxstyle="round,pad=0.12",
                        facecolor="#F5F0FB", edgecolor=C_PURPLE,
                        linewidth=1.5, linestyle="dashed", zorder=3)
ax.add_patch(emb_r)
ax.text(rbox_cx, BOT_Y + 0.18,
        "EMBEDDING OUTPUT",
        ha="center", va="center", fontsize=8.5,
        color=C_PURPLE, fontweight="bold", zorder=4)
ax.text(rbox_cx, BOT_Y - 0.12,
        "emb.detach()   Shape: (B, 512)",
        ha="center", va="center", fontsize=7.2, color="#555", zorder=4)
ax.text(rbox_cx, BOT_Y - 0.38,
        "Returned for downstream analysis",
        ha="center", va="center", fontsize=7.2, color="#555", zorder=4)

# ── Legend ────────────────────────────────────────────────────────────────────
legend_y = 0.28
legend_items = [
    (C_BLUE,   "Input / Linear"),
    (C_GREEN,  "Encoder (ResNet18)"),
    (C_PURPLE, "Embedding"),
    (C_ORANGE, "Dropout / Activation"),
    (C_RED,    "Output"),
    (C_GOLD,   "Loss Function"),
]
lx = 1.0
for col, lbl in legend_items:
    patch = mpatches.Patch(facecolor=col, edgecolor="black", linewidth=0.8)
    ax.text(lx + 0.22, legend_y, lbl, ha="left", va="center",
            fontsize=7.0, color="black", zorder=6)
    r = FancyBboxPatch((lx, legend_y - 0.12), 0.18, 0.24,
                       boxstyle="square,pad=0",
                       facecolor=col, edgecolor="black",
                       linewidth=0.8, zorder=5)
    ax.add_patch(r)
    lx += 1.65 + len(lbl) * 0.05

# Gray outside-model
ax.plot([lx, lx + 0.18], [legend_y, legend_y],
        color=C_GRAY, lw=1.5, linestyle="dashed", zorder=5)
ax.text(lx + 0.24, legend_y, "Outside Model", ha="left", va="center",
        fontsize=7.0, color="black", zorder=6)

plt.tight_layout(pad=0.5)
out = "arch_ispy_nnsvg.png"
plt.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
plt.close()
print(f"Saved: {out}")
