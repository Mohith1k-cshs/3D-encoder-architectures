"""Loss-curve & AUC-trajectory visualisation for SegResNetDS2 HPC training logs.

Parses fold-by-fold loss/AUC trajectories from SegResNetDS2 training text logs
(produced by trainer_v2.py) and generates:
  - A per-fold overlaid figure (train loss, val loss, val AUC in 1×2 panels)
  - A combined summary figure with all folds.

The log format is:

    Epoch   1/1000  train_loss=0.1869  val_loss=0.1479  val_AUC=0.4481  lr=3.40e-05  (57.5s)
    ...
    Early stopping at epoch 114 (best=64, AUC=0.6699)
    Fold 1 complete: best_epoch=64, outer_AUC std=0.6699  TTA=0.6547

Usage
-----
    cd 3D-SegResNetDS2
    python plot_loss_curves_segresnetds2.py
    python plot_loss_curves_segresnetds2.py --log "C:/Users/kanthamnenm/Downloads/SegResNetDS2_Duke.txt"
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Force UTF-8 stdout on Windows
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ──────────────────────────────────────────────
#  Regex patterns (compatible with trainer_v2.py output)
# ──────────────────────────────────────────────

EPOCH_RE = re.compile(
    r"^\s*Epoch\s+(?P<epoch>\d+)/\d+\s+"
    r"train_loss=(?P<loss>[-+0-9.eE]+)\s+"
    r"val_loss=(?P<val_loss>[-+0-9.eE]+)\s+"
    r"val_AUC=(?P<val_auc>[-+0-9.eE]+)"
)

# Fold header: "  FOLD 1/5  (train=220, val=56)"
FOLD_HEADER_RE = re.compile(
    r"^\s*FOLD\s+(\d+)\s*/\s*(\d+)\s+\(train=\d+,\s*val=\d+\)\s*$"
)

# Early stopping: "  Early stopping at epoch 114 (best=64, AUC=0.6699)"
EARLY_STOP_RE = re.compile(
    r"Early stopping at epoch\s+(\d+)\s+\(best=(?P<best>\d+),\s*AUC=([-+0-9.eE]+)\)"
)

# Fold complete: "  Fold 1 complete: best_epoch=64, outer_AUC std=0.6699  TTA=0.6547"
FOLD_COMPLETE_RE = re.compile(
    r"Fold\s+(\d+)\s+complete:\s+best_epoch=(?P<best>\d+),\s+"
    r"outer_AUC\s+std=(?P<auc>[-+0-9.eE]+)\s+TTA=([-+0-9.eE]+)"
)

# Mean AUC summary: "  Mean AUC (std): 0.7400 ± 0.0394"
MEAN_AUC_RE = re.compile(
    r"Mean AUC(?:\s+\(std\))?:\s+([-+0-9.eE]+)\s*±\s*([-+0-9.eE]+)"
)


# ──────────────────────────────────────────────
#  Data containers
# ──────────────────────────────────────────────

@dataclass
class EpochRecord:
    epoch: int
    loss: float
    val_loss: float
    val_auc: float


@dataclass
class FoldRecord:
    fold_idx: int
    epochs: List[EpochRecord] = field(default_factory=list)
    early_stop_epoch: Optional[int] = None
    final_auc: Optional[float] = None


# ──────────────────────────────────────────────
#  Log parser
# ──────────────────────────────────────────────

def parse_segresnetds2_log(path: Path) -> List[FoldRecord]:
    """Parse a SegResNetDS2 trainer_v2 text log into per-fold records."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    folds: List[FoldRecord] = []
    current_fold: Optional[FoldRecord] = None
    mean_auc: Optional[float] = None
    std_auc: Optional[float] = None

    for line in text.splitlines():
        # Fold header
        m_fold = FOLD_HEADER_RE.match(line)
        if m_fold:
            new_idx = int(m_fold.group(1))
            if not folds or folds[-1].fold_idx != new_idx:
                current_fold = FoldRecord(fold_idx=new_idx)
                folds.append(current_fold)
            else:
                current_fold = folds[-1]
            continue

        # Epoch telemetry
        m_ep = EPOCH_RE.match(line)
        if m_ep and current_fold is not None:
            try:
                current_fold.epochs.append(
                    EpochRecord(
                        epoch=int(m_ep.group("epoch")),
                        loss=float(m_ep.group("loss")),
                        val_loss=float(m_ep.group("val_loss")),
                        val_auc=float(m_ep.group("val_auc")),
                    )
                )
            except ValueError:
                continue

        # Early stopping
        m_stop = EARLY_STOP_RE.search(line)
        if m_stop and current_fold is not None:
            try:
                current_fold.early_stop_epoch = int(m_stop.group(1))
            except ValueError:
                pass

        # Per-fold complete line (gives final AUC)
        m_done = FOLD_COMPLETE_RE.search(line)
        if m_done and current_fold is not None:
            try:
                current_fold.final_auc = float(m_done.group("auc"))
            except ValueError:
                pass

        # Mean AUC summary
        m_mean = MEAN_AUC_RE.search(line)
        if m_mean and mean_auc is None:
            try:
                mean_auc = float(m_mean.group(1))
                std_auc = float(m_mean.group(2))
            except ValueError:
                pass

    # Drop trailing empty fold
    if folds and not folds[-1].epochs:
        folds.pop()

    return folds, mean_auc, std_auc


# ──────────────────────────────────────────────
#  Plotting
# ──────────────────────────────────────────────

FOLD_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]


def _plot_loss_panel(ax, folds: List[FoldRecord], panel: str) -> None:
    """Plot either 'loss' (train + val) or 'auc' (val AUC) on *ax*."""
    for i, fold in enumerate(folds):
        if not fold.epochs:
            continue
        color = FOLD_COLORS[i % len(FOLD_COLORS)]
        epochs = [e.epoch for e in fold.epochs]
        label = f"Fold {fold.fold_idx}"
        if fold.early_stop_epoch is not None:
            label += f" (stop@{fold.early_stop_epoch})"

        if panel == "loss":
            train_loss = [e.loss for e in fold.epochs]
            val_loss = [e.val_loss for e in fold.epochs]
            ax.plot(epochs, train_loss, color=color, linestyle="-", linewidth=1.4,
                    label=f"{label} train")
            ax.plot(epochs, val_loss, color=color, linestyle="--", linewidth=1.2,
                    alpha=0.75, label=f"{label} val")
            ax.set_ylabel("Loss (focal)", fontsize=10, fontweight="bold")
            ax.set_yscale("log")
        else:  # auc
            auc = [e.val_auc for e in fold.epochs]
            ax.plot(epochs, auc, color=color, linewidth=1.6, label=label,
                    marker="o", markersize=2.5)
            ax.set_ylabel("Validation AUC", fontsize=10, fontweight="bold")
            ax.set_ylim(0.0, 1.0)


def plot_segresnetds2_run(
    folds: List[FoldRecord],
    mean_auc: Optional[float],
    std_auc: Optional[float],
    outdir: Path,
    title: str = "SegResNetDS2 — Duke (276 patients)",
    tag: str = "segresnetds2_duke",
) -> Path:
    """Generate a 1×2 figure (loss + AUC) for a single SegResNetDS2 run."""
    n_folds = len(folds)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), facecolor="white")

    for ax, panel in zip(axes, ("loss", "auc")):
        ax.set_facecolor("#fbfbfb")
        _plot_loss_panel(ax, folds, panel=panel)
        ax.set_xlabel("Epoch", fontsize=10, fontweight="bold")
        ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.7)
        ax.set_axisbelow(True)
        panel_title = "Training & Validation Loss" if panel == "loss" else "Validation AUC"
        ax.set_title(panel_title, fontsize=11, fontweight="bold", pad=8)
        ax.legend(loc="best", fontsize=7, framealpha=0.9)

    mean_str = ""
    if mean_auc is not None and std_auc is not None:
        mean_str = f"   |   Mean AUC: {mean_auc:.4f} ± {std_auc:.4f}"
    fig.suptitle(
        f"{title}  ·  {n_folds}-fold CV{mean_str}",
        fontsize=13, fontweight="bold", color="#70AD47", y=1.02,
    )
    plt.tight_layout()
    out_path = outdir / f"loss_curve_{tag}.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def plot_fold_grid(
    folds: List[FoldRecord],
    mean_auc: Optional[float],
    std_auc: Optional[float],
    outdir: Path,
    title: str = "SegResNetDS2 — Duke (276 patients)",
    tag: str = "segresnetds2_duke",
) -> Path:
    """Generate a per-fold 3-column grid showing train loss, val loss, and
    val AUC for each fold individually."""
    n_folds = len(folds)
    fig, axes = plt.subplots(
        n_folds, 3, figsize=(16, 2.8 * n_folds), facecolor="white"
    )
    if n_folds == 1:
        axes = axes.reshape(1, -1)

    panel_names = ["Train Loss", "Validation Loss", "Validation AUC"]
    for row_i, fold in enumerate(folds):
        epochs = [e.epoch for e in fold.epochs]
        color = FOLD_COLORS[row_i % len(FOLD_COLORS)]
        fold_label = f"Fold {fold.fold_idx}"
        if fold.early_stop_epoch is not None:
            fold_label += f" (stop@{fold.early_stop_epoch})"

        # Train loss
        ax = axes[row_i, 0]
        ax.set_facecolor("#fbfbfb")
        ax.plot(epochs, [e.loss for e in fold.epochs], color=color, linewidth=1.6,
                marker=".", markersize=3)
        ax.set_ylabel("Train Loss", fontsize=9, fontweight="bold")
        ax.set_title(f"{fold_label} — Train Loss", fontsize=10, fontweight="bold", color=color)
        ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.7)
        ax.set_yscale("log")

        # Val loss
        ax = axes[row_i, 1]
        ax.set_facecolor("#fbfbfb")
        ax.plot(epochs, [e.val_loss for e in fold.epochs], color=color, linewidth=1.6,
                marker=".", markersize=3)
        ax.set_ylabel("Val Loss", fontsize=9, fontweight="bold")
        ax.set_title(f"{fold_label} — Val Loss", fontsize=10, fontweight="bold", color=color)
        ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.7)
        ax.set_yscale("log")

        # Val AUC
        ax = axes[row_i, 2]
        ax.set_facecolor("#fbfbfb")
        ax.plot(epochs, [e.val_auc for e in fold.epochs], color=color, linewidth=1.6,
                marker="o", markersize=3)
        ax.set_ylabel("Val AUC", fontsize=9, fontweight="bold")
        ax.set_title(f"{fold_label} — Val AUC", fontsize=10, fontweight="bold", color=color)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.7)

        for ax in axes[row_i]:
            ax.set_xlabel("Epoch", fontsize=8)
            ax.set_axisbelow(True)

    mean_str = ""
    if mean_auc is not None and std_auc is not None:
        mean_str = f"   |   Mean AUC: {mean_auc:.4f} ± {std_auc:.4f}"
    fig.suptitle(
        f"{title}  ·  Per-Fold Detail{mean_str}",
        fontsize=14, fontweight="bold", color="#70AD47", y=1.01,
    )
    plt.tight_layout()
    out_path = outdir / f"loss_curve_{tag}_per_fold.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


# ──────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument(
        "--log",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "HPC_Logs" / "SegResNetDS2_Duke.txt",
        help="Path to the SegResNetDS2 training log text file",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path(__file__).resolve().parent / "plots",
        help="Output directory for PNG plots (default: ./3D-SegResNetDS2/plots)",
    )
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Override figure title (auto-detected from log filename if not given)",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Override output filename tag (auto-detected from log filename if not given)",
    )
    args = parser.parse_args()

    if not args.log.exists():
        print(f"ERROR: log file not found: {args.log}", file=sys.stderr)
        return 1

    args.outdir.mkdir(parents=True, exist_ok=True)

    folds, mean_auc, std_auc = parse_segresnetds2_log(args.log)

    if not folds:
        print(f"ERROR: no folds found in {args.log}", file=sys.stderr)
        return 1

    # ── Summary to console ──
    print(f"Parsed {args.log}")
    print(f"  Folds: {len(folds)}")
    total_epochs = sum(len(f.epochs) for f in folds)
    print(f"  Total epoch lines: {total_epochs}")
    for f in folds:
        auc_str = f"{f.final_auc:.4f}" if f.final_auc is not None else "n/a"
        print(f"    Fold {f.fold_idx}: epochs={len(f.epochs):3d}  "
              f"best_auc={auc_str}  early_stop={f.early_stop_epoch}")
    if mean_auc is not None:
        print(f"  Mean AUC: {mean_auc:.4f} ± {std_auc:.4f}")

    # ── Generate plots ──
    # Auto-detect dataset from log filename
    fname_upper = args.log.stem.upper()
    if "ISPY1" in fname_upper:
        dataset_label = "ISPY-1 (172 patients)"
        ds_color = "#4472C4"
    elif "ISPY2" in fname_upper:
        dataset_label = "ISPY-2 (982 patients)"
        ds_color = "#ED7D31"
    else:
        dataset_label = "Duke (276 patients)"
        ds_color = "#70AD47"

    title = args.title or f"SegResNetDS2 — {dataset_label}"
    tag = args.tag or f"segresnetds2_{dataset_label.split()[0].lower().replace('-', '')}"
    # Normalise tag: "ispy-1" -> "ispy1"
    tag = tag.replace("-", "")

    out1 = plot_segresnetds2_run(
        folds, mean_auc, std_auc, args.outdir, title=title, tag=tag,
    )
    print(f"  Saved combined plot: {out1}")

    out2 = plot_fold_grid(
        folds, mean_auc, std_auc, args.outdir, title=title, tag=tag,
    )
    print(f"  Saved per-fold grid:  {out2}")

    return 0


if __name__ == "__main__":
    sys.exit(main())