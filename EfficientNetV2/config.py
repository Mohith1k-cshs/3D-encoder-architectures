"""
Configuration for 3D EfficientNetV2-S trained on BreastDCEDL min-crop
NIfTI data.

4-channel input in (C, Z, Y, X) convention -- depth first:
  C=0 : pre-contrast        S_pre   -- full crop, breast tissue retained
  C=1 : early post-contrast S_early -- full crop
  C=2 : late  post-contrast S_late  -- full crop
  C=3 : FTV binary mask     -- guidance/attention channel for the model;
                               DCE channels are NOT zeroed outside FTV so
                               peritumoral context is preserved.

EfficientNetV2-S head produces a 1280-d embedding (the canonical
EfficientNetV2 feature_size).  We scale `hidden_dim` to 256 to match
the larger embedding (same trick as 3D-DenseNet121 which doubles
hidden_dim from 128 to 256).  Trainer patch:
  `cfg.embedding_dim` and `cfg.hidden_dim` are read by build_model().

The preprocessing pipeline (NIfTI -> 1mm iso -> FTV -> robust z-score)
is identical to 3D-Resnet18.  See `dataset.py` and `dataset_duke.py`
for the per-channel normalisation / masking.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple


@dataclass
class Config:

    # ── Data paths ────────────────────────────────────────────────
    data_root: Path = Path(
        "C:/Users/kanthamnenm/Downloads/BreastDCEDL_Min_crops"
        "/BreastDCEDL_ISPY1_min_crop/BreastDCEDL_ISPY1_min_crop"
    )
    metadata_csv: Path = Path(
        "C:/Users/kanthamnenm/Projects/3D-encoder-architectures"
        "/BreastDCEDL-main/BreastDCEDL_metadata_min_crop.csv"
    )
    output_dir: Path = Path("./breastdcel_effnetv2_outputs")

    # Optional: directory of pre-saved {pid}.pt files for fast cache loading
    preprocessed_dir: Path = None
    clinical_csv:     Path = None
    annotation_xlsx:  Path = Path("./dummy_unused.xlsx")

    # ── Dataset variant ──────────────────────────────────────────
    dataset: str = "spy1"           # "spy1" (ISPY1) or "spy2" (ISPY2) or "duke"

    # ── FTV ───────────────────────────────────────────────────────
    ftv_threshold: float = 70.0     # percent early enhancement for FTV

    # ── Model ────────────────────────────────────────────────────
    n_input_channels: int = 4       # pre, early post, late post, FTV mask
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)

    # EfficientNetV2-S produces a 1280-d embedding (Head conv).
    # hidden_dim is scaled up to 256 to match the larger embedding
    # (mirrors the trick used in 3D-DenseNet121).
    embedding_dim: int = 1280
    hidden_dim:    int = 256

    # ── Intensity normalization ───────────────────────────────────
    clip_percentiles: Tuple[float, float] = (1.0, 99.0)
    log_channels: List[int] = field(default_factory=list)  # no log for enhancement

    # ── Training ─────────────────────────────────────────────────
    batch_size:    int   = 8
    learning_rate: float = 1e-4
    weight_decay:  float = 1e-4
    epochs:        int   = 100
    patience:      int   = 20
    dropout:       float = 0.5
    outer_folds:   int   = 5
    seed:          int   = 42
    device:        str   = "cuda"
    num_workers:   int   = 4
    pin_memory:    bool  = True

    # ── Augmentation ─────────────────────────────────────────────
    aug_flip_prob:      float              = 0.5
    aug_rotate_range:   float              = 0.1
    aug_scale_range:    Tuple[float, float] = (0.9, 1.1)
    aug_intensity_shift: float             = 0.05

    def __post_init__(self):
        self.data_root    = Path(self.data_root)
        self.metadata_csv = Path(self.metadata_csv)
        self.output_dir   = Path(self.output_dir)
        self.clinical_csv = self.metadata_csv
        if self.preprocessed_dir is not None:
            self.preprocessed_dir = Path(self.preprocessed_dir)
