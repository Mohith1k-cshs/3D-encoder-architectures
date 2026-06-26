"""
plot_arch_duke_training_nnsvg.py
NN-SVG-style Duke Pipeline Diagram 2 — Full 3D ResNet18 Training Pipeline.

White background, two-row layout:
  TOP ROW : compact preprocessing boxes
  BOTTOM ROW: 3D cuboid NN-SVG encoder blocks
  RIGHT SIDE: vertical head blocks

Generates: arch_duke_training_nnsvg.png
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np

# ── Palette ──────────────────────────────────────────────────────────────────
C_BLUE   = "#4A90D9"
C_GREEN  = "#5BA85B"
C_PURPLE = "#8E6BB5"
C_ORANGE = "#E8943A"
C_RED    = "#E87070"
C_GOLD   = "#D4A017"
C_GRAY   = "#AAAAAA"

FIG_W, FIG_H = 28, 14

MAX_H = 2.8
MAX_D = 0.85
FW    = 0.38


# ── Color helpers ─────────────────────────────────────────────────────────────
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


# ── Visual sizing ─────────────────────────────────────────────────────────────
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
    dx = depth * 0.55
    dy = depth * 0.32

    front = FancyBboxPatch(
        (cx - fw / 2, cy - fh / 2), fw, fh,
        boxstyle="square,pad=0",
        facecolor=color, edgecolor="black",
        linewidth=0.9, zorder=zorder
    )
    ax.add_patch(front)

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

    return dx, dy


# ── Head block ────────────────────────────────────────────────────────────────
def head_block(ax, cx, cy, w, h, color, label_main, label_shape, fs=8.0):
    r = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                       boxstyle="round,pad=0.08",
                       facecolor=color, edgecolor="black",
                       linewidth=1.0, zorder=4)
    ax.add_patch(r)
    ax.text(cx - 0.1, cy, label_main, ha="center", va="center",
            fontsize=fs, color="white", fontweight="bold", zorder=5)
    ax.text(cx + w / 2 + 0.55, cy, label_shape, ha="center", va="center",
            fontsize=6.0, color="#333333", zorder=5,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#F5F5F5",
                      edgecolor="#999999", linewidth=0.6))


# ── Compact preprocessing box ─────────────────────────────────────────────────
def prep_box(ax, cx, cy, w, h, color, label_main, label_shape, fs=7.8):
    r = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                       boxstyle="round,pad=0.10",
                       facecolor=color, edgecolor="black",
                       linewidth=1.0, zorder=4)
    ax.add_patch(r)
    ax.text(cx, cy + (0.13 if label_shape else 0), label_main,
            ha="center", va="center",
            fontsize=fs, color="white", fontweight="bold", zorder=5,
            multialignment="center")
    if label_shape:
        ax.text(cx, cy - 0.22, label_shape,
                ha="center", va="center",
                fontsize=6.0, color="#EEEEEE", zorder=5)


# ─────────────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, FIG_W)
ax.set_ylim(0, FIG_H)
ax.axis("off")
fig.patch.set_facecolor("white")
ax.set_facecolor("white")

# ── Title ─────────────────────────────────────────────────────────────────────
ax.text(FIG_W / 2, FIG_H - 0.28,
        "Duke Pipeline — Diagram 2   |   3D ResNet18 Duke Training Pipeline",
        ha="center", va="top", fontsize=13,
        color="black", fontweight="bold", zorder=6)
ax.text(FIG_W / 2, FIG_H - 0.68,
        "279 neo-adjuvant patients  ·  n_input_channels=4  ·  roi_size=(32,64,64)",
        ha="center", va="top", fontsize=9, color="#555555", zorder=6)

# ═══════════════════════════════════════════════════════════
# TOP ROW — preprocessing boxes
# ═══════════════════════════════════════════════════════════
PREP_Y   = FIG_H - 2.45
PREP_H   = 1.10
PREP_W   = 2.55
PREP_GAP = 0.30

prep_items = [
    (C_BLUE,   "Raw DCE\nLoad",         "(n_z, n_xy, n_xy)"),
    (C_PURPLE, "MAMA-MIA\nMask Align",  "(n_z, n_xy, n_xy)"),
    (C_PURPLE, "FTV\nMask",             "(n_z, n_xy, n_xy) bool"),
    (C_BLUE,   "4-ch\nStack",           "(4, n_z, n_xy, n_xy)"),
    (C_GREEN,  "Resize\n(32,64,64)",    "(4, 32, 64, 64)"),
    (C_ORANGE, "Robust\nZ-score",       "(4, 32, 64, 64) norm"),
]

n_prep  = len(prep_items)
total_prep_w = n_prep * PREP_W + (n_prep - 1) * PREP_GAP
prep_start_x = 1.0
prep_cxs = [prep_start_x + i * (PREP_W + PREP_GAP) + PREP_W / 2
            for i in range(n_prep)]

for i, (col, lbl, shp) in enumerate(prep_items):
    prep_box(ax, prep_cxs[i], PREP_Y, PREP_W, PREP_H, col, lbl, shp)
    if i < n_prep - 1:
        ax.annotate("", xy=(prep_cxs[i + 1] - PREP_W / 2, PREP_Y),
                    xytext=(prep_cxs[i] + PREP_W / 2, PREP_Y),
                    arrowprops=dict(arrowstyle="->", color="black", lw=1.1),
                    zorder=5)

# Duke differences annotation box (top-left)
diff_cx = 0.55 + 3.6
diff_cy = PREP_Y - PREP_H / 2 - 0.78
diff_w  = n_prep * (PREP_W + PREP_GAP) - PREP_GAP + 0.2
diff_r = FancyBboxPatch((prep_start_x - 0.1, diff_cy - 0.44),
                         diff_w, 0.88,
                         boxstyle="round,pad=0.08",
                         facecolor="#FFF3E0", edgecolor=C_ORANGE,
                         linewidth=1.2, linestyle="dashed", zorder=3)
ax.add_patch(diff_r)
ax.text(prep_start_x - 0.1 + diff_w / 2, diff_cy + 0.16,
        "Duke differences vs ISPY:",
        ha="center", va="center", fontsize=7.5,
        color=C_ORANGE, fontweight="bold", zorder=4)
ax.text(prep_start_x - 0.1 + diff_w / 2, diff_cy - 0.16,
        "Raw NIfTI load (NO canonical)  |  MAMA-MIA mask alignment (see Diagram 1)  |  FTV from aligned mask + PE% threshold",
        ha="center", va="center", fontsize=7.0, color="#555", zorder=4)

# ═══════════════════════════════════════════════════════════
# BOTTOM ROW — encoder 3D blocks
# ═══════════════════════════════════════════════════════════
ENC_Y    = PREP_Y - PREP_H / 2 - 1.90

enc_specs = [
    ("Conv1\n7x7x7 s2",   "(B,64,16,32,32)",  64,  32, 32, C_GREEN),
    ("MaxPool\n3x3x3 s2",  "(B,64,8,16,16)",   64,  16, 16, C_GREEN),
    ("Layer1\nx2 64ch",    "(B,64,8,16,16)",    64,  16, 16, C_GREEN),
    ("Layer2\nx2 128ch",   "(B,128,4,8,8)",    128,   8,  8, C_GREEN),
    ("Layer3\nx2 256ch",   "(B,256,2,4,4)",    256,   4,  4, C_GREEN),
    ("Layer4\nx2 512ch",   "(B,512,1,2,2)",    512,   2,  2, C_GREEN),
    ("GAP\n1x1x1",         "(B,512)",           512,   1,  1, C_GREEN),
]

# Input block on far left of bottom row
INP_X     = prep_start_x
INP_W     = 1.05
INP_H     = vis_height(64, 64)
ENC_GAP   = 0.28

inp_cx = INP_X + INP_W / 2
inp_cy = ENC_Y

# White outer with blue fill
r_inp = FancyBboxPatch((inp_cx - INP_W / 2, inp_cy - INP_H / 2),
                       INP_W, INP_H,
                       boxstyle="square,pad=0",
                       facecolor=C_BLUE, edgecolor="black",
                       linewidth=1.0, zorder=3)
ax.add_patch(r_inp)

ch_colors = ["#2E6DA4", "#3A8FA8", "#2E8B6A", "#7B5EA7"]
ch_labels = ["Ch0\nS_pre", "Ch1\nS_early", "Ch2\nS_late", "Ch3\nFTV"]
sw = INP_W / 4
for i, (cc, cl) in enumerate(zip(ch_colors, ch_labels)):
    sx = inp_cx - INP_W / 2 + sw * i
    sr = mpatches.Rectangle((sx, inp_cy - INP_H / 2),
                             sw, INP_H,
                             facecolor=cc, edgecolor="black",
                             linewidth=0.4, zorder=4)
    ax.add_patch(sr)
    ax.text(sx + sw / 2, inp_cy, cl,
            ha="center", va="center", fontsize=4.8,
            color="white", fontweight="bold", zorder=5)

ax.text(inp_cx, inp_cy + INP_H / 2 + 0.12,
        "Input", ha="center", va="bottom",
        fontsize=7.0, color="black", fontweight="bold", zorder=6)
ax.text(inp_cx, inp_cy - INP_H / 2 - 0.10,
        "(B,4,32,64,64)", ha="center", va="top",
        fontsize=5.6, color="#333333", zorder=6)

# Encoder block positions
ENC_START_X = inp_cx + INP_W / 2 + ENC_GAP * 1.5
x_cursor = ENC_START_X
block_xs  = []
block_fhs = []
block_ds  = []
block_dxs = []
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

# Arrow input -> first encoder
ax.annotate("", xy=(ENC_START_X, ENC_Y),
            xytext=(inp_cx + INP_W / 2, ENC_Y),
            arrowprops=dict(arrowstyle="->", color="black", lw=1.1),
            zorder=5)

enc_right_edges = []
for i, (lt, lb, C, H, W, col) in enumerate(enc_specs):
    cx  = block_xs[i]
    fh  = block_fhs[i]
    d   = block_ds[i]
    dx  = block_dxs[i]
    draw_3d_block(ax, cx, ENC_Y, FW, fh, d, col)

    ax.text(cx + dx / 2, ENC_Y + fh / 2 + d * 0.32 + 0.09,
            lt, ha="center", va="bottom",
            fontsize=6.5, color="black", fontweight="bold", zorder=6)
    ax.text(cx + dx / 2, ENC_Y - fh / 2 - 0.09,
            lb, ha="center", va="top",
            fontsize=5.4, color="#333333", zorder=6)

    right_x = cx + FW / 2 + dx
    enc_right_edges.append(right_x)

    if i < len(enc_specs) - 1:
        next_left = block_xs[i + 1] - FW / 2
        ax.annotate("", xy=(next_left, ENC_Y),
                    xytext=(right_x, ENC_Y),
                    arrowprops=dict(arrowstyle="->", color="black", lw=0.9),
                    zorder=5)

# Encoder dashed border
enc_all_left  = block_xs[0] - FW / 2 - 0.18
enc_all_right = enc_right_edges[-1] + 0.18
enc_top       = ENC_Y + max(block_fhs) / 2 + max(b * 0.32 for b in block_ds) + 0.42
enc_bot       = ENC_Y - max(block_fhs) / 2 - 0.52
enc_box = FancyBboxPatch((enc_all_left, enc_bot),
                          enc_all_right - enc_all_left, enc_top - enc_bot,
                          boxstyle="round,pad=0.08",
                          facecolor="none", edgecolor=C_GREEN,
                          linewidth=1.5, linestyle="dashed", zorder=2)
ax.add_patch(enc_box)
ax.text((enc_all_left + enc_all_right) / 2, enc_top + 0.08,
        "2. MONAI 3D ResNet18 ENCODER",
        ha="center", va="bottom", fontsize=8.0,
        color=C_GREEN, fontweight="bold", zorder=6)

# ── Preprocessing -> Input arrow (top row to bottom row) ───────────────────────
last_prep_cx = prep_cxs[-1]
last_prep_bot = PREP_Y - PREP_H / 2
ax.annotate("", xy=(inp_cx, inp_cy + INP_H / 2 + 0.06),
            xytext=(last_prep_cx, last_prep_bot),
            arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.5,
                            connectionstyle="arc3,rad=0.2"),
            zorder=5)

# ── Embedding block ────────────────────────────────────────────────────────────
emb_x  = enc_right_edges[-1] + 0.55
emb_fw = FW + 0.12
emb_fh = max(vis_height(1, 1), 1.0)
emb_d  = vis_depth(512)
emb_dx = emb_d * 0.55
emb_cx = emb_x + emb_fw / 2

ax.annotate("", xy=(emb_x, ENC_Y),
            xytext=(enc_right_edges[-1], ENC_Y),
            arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
            zorder=5)
ax.text((enc_right_edges[-1] + emb_x) / 2, ENC_Y + 0.16,
        "encoder.fc\n-> nn.Identity()",
        ha="center", va="bottom", fontsize=5.5, color="#555", zorder=6)

draw_3d_block(ax, emb_cx, ENC_Y, emb_fw, emb_fh, emb_d, C_PURPLE)
ax.text(emb_cx + emb_dx / 2, ENC_Y + emb_fh / 2 + emb_d * 0.32 + 0.09,
        "512-d\nEmbedding",
        ha="center", va="bottom", fontsize=6.5,
        color="black", fontweight="bold", zorder=6)
ax.text(emb_cx + emb_dx / 2, ENC_Y - emb_fh / 2 - 0.09,
        "(B, 512)",
        ha="center", va="top", fontsize=5.6, color="#333333", zorder=6)

emb_right_x = emb_cx + emb_fw / 2 + emb_dx

emb_box = FancyBboxPatch(
    (emb_cx - emb_fw / 2 - 0.15, ENC_Y - emb_fh / 2 - 0.26),
    emb_fw + emb_dx + 0.30,
    emb_fh + emb_d * 0.32 + 0.52,
    boxstyle="round,pad=0.08",
    facecolor="none", edgecolor=C_PURPLE,
    linewidth=1.4, linestyle="dashed", zorder=2)
ax.add_patch(emb_box)
ax.text(emb_cx + emb_dx / 2, ENC_Y + emb_fh / 2 + emb_d * 0.32 + 0.42,
        "3. EMBEDDING",
        ha="center", va="bottom", fontsize=7.5,
        color=C_PURPLE, fontweight="bold", zorder=6)

# ── HEAD (vertical, right side) ────────────────────────────────────────────────
HEAD_X  = emb_right_x + 1.70
HEAD_W  = 2.6
HEAD_H  = 0.52
HEAD_DY = 0.74

head_items = [
    (C_ORANGE, "Dropout(0.5)",    "(B, 512)"),
    (C_BLUE,   "Linear 512->128", "(B, 128)"),
    (C_ORANGE, "ReLU",            "(B, 128)"),
    (C_ORANGE, "Dropout(0.5)",    "(B, 128)"),
    (C_BLUE,   "Linear 128->1",   "(B, 1)"),
    (C_RED,    "Raw Logit",        "(B, 1)"),
]

HEAD_TOP_Y = ENC_Y + (len(head_items) - 1) * HEAD_DY / 2.0

# Arrow embedding -> head top
ax.annotate("", xy=(HEAD_X - HEAD_W / 2, HEAD_TOP_Y),
            xytext=(emb_right_x, ENC_Y),
            arrowprops=dict(arrowstyle="->", color="black", lw=1.2,
                            connectionstyle="arc3,rad=-0.12"),
            zorder=5)

for i, (col, lbl, shp) in enumerate(head_items):
    hy = HEAD_TOP_Y - i * HEAD_DY
    head_block(ax, HEAD_X, hy, HEAD_W, HEAD_H, col, lbl, shp)
    if i < len(head_items) - 1:
        ax.annotate("", xy=(HEAD_X, hy - HEAD_H / 2 - (HEAD_DY - HEAD_H) + 0.04),
                    xytext=(HEAD_X, hy - HEAD_H / 2),
                    arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
                    zorder=5)

# ── Bottom annotation boxes ─────────────────────────────────────────────────
BOT_Y  = enc_bot - 1.45
box_w  = 7.8
box_h  = 1.05
lbox_cx = FIG_W / 2 - box_w / 2 - 0.2
rbox_cx = FIG_W / 2 + box_w / 2 + 0.2

loss_r = FancyBboxPatch((lbox_cx - box_w / 2, BOT_Y - box_h / 2),
                         box_w, box_h,
                         boxstyle="round,pad=0.10",
                         facecolor="#FFF8E7", edgecolor=C_GOLD,
                         linewidth=1.5, linestyle="dashed", zorder=3)
ax.add_patch(loss_r)
ax.text(lbox_cx, BOT_Y + 0.17,
        "LOSS FUNCTION",
        ha="center", va="center", fontsize=8.5,
        color=C_GOLD, fontweight="bold", zorder=4)
ax.text(lbox_cx, BOT_Y - 0.10,
        "BCEWithLogitsLoss(pos_weight=n_neg/n_pos)",
        ha="center", va="center", fontsize=7.0, color="#555", zorder=4)
ax.text(lbox_cx, BOT_Y - 0.36,
        "Class-Balanced Focal Loss (trainer_v2)",
        ha="center", va="center", fontsize=7.0, color="#555", zorder=4)

emb_r = FancyBboxPatch((rbox_cx - box_w / 2, BOT_Y - box_h / 2),
                        box_w, box_h,
                        boxstyle="round,pad=0.10",
                        facecolor="#F5F0FB", edgecolor=C_PURPLE,
                        linewidth=1.5, linestyle="dashed", zorder=3)
ax.add_patch(emb_r)
ax.text(rbox_cx, BOT_Y + 0.17,
        "EMBEDDING OUTPUT",
        ha="center", va="center", fontsize=8.5,
        color=C_PURPLE, fontweight="bold", zorder=4)
ax.text(rbox_cx, BOT_Y - 0.10,
        "emb.detach()   Shape: (B, 512)",
        ha="center", va="center", fontsize=7.0, color="#555", zorder=4)
ax.text(rbox_cx, BOT_Y - 0.36,
        "Returned for downstream analysis",
        ha="center", va="center", fontsize=7.0, color="#555", zorder=4)

# ── Legend ─────────────────────────────────────────────────────────────────────
legend_y = 0.30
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
    r = FancyBboxPatch((lx, legend_y - 0.12), 0.18, 0.24,
                       boxstyle="square,pad=0",
                       facecolor=col, edgecolor="black",
                       linewidth=0.8, zorder=5)
    ax.add_patch(r)
    ax.text(lx + 0.22, legend_y, lbl, ha="left", va="center",
            fontsize=7.0, color="black", zorder=6)
    lx += 1.65 + len(lbl) * 0.05

ax.plot([lx, lx + 0.18], [legend_y, legend_y],
        color=C_GRAY, lw=1.5, linestyle="dashed", zorder=5)
ax.text(lx + 0.24, legend_y, "Outside Model", ha="left", va="center",
        fontsize=7.0, color="black", zorder=6)

plt.tight_layout(pad=0.5)
out = "arch_duke_training_nnsvg.png"
plt.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
plt.close()
print(f"Saved: {out}")
