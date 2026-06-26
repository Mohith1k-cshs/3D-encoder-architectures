"""
Base configuration for 3D SegResNetDS2 training.

Mirrors the existing 3D-ResNet18/50 configuration surface so dataset and
trainer modules can be reused unchanged while swapping only the model.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple


@dataclass
class Config:

    # Data paths (default placeholders; overridden by HPC config classes)
    data_root: Path = Path(
        "C:/Users/kanthamnenm/Downloads/BreastDCEDL_Min_crops"
        "/BreastDCEDL_ISPY1_min_crop/BreastDCEDL_ISPY1_min_crop"
    )
    metadata_csv: Path = Path(
        "C:/Users/kanthamnenm/Projects/3D-encoder-architectures"
        "/BreastDCEDL-main/BreastDCEDL_metadata_min_crop.csv"
    )
    output_dir: Path = Path("./breastdcel_segresnetds2_outputs")

    # Optional cache directory of pre-saved {pid}.pt files
    preprocessed_dir: Path = None
    clinical_csv: Path = None
    annotation_xlsx: Path = Path("./dummy_unused.xlsx")

    # Dataset variant
    dataset: str = "spy1"  # "spy1", "spy2", "duke"

    # FTV
    ftv_threshold: float = 70.0

    # Input tensor
    n_input_channels: int = 4
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)

    # SegResNetDS2 encoder settings
    spatial_dims: int = 3
    segresnet_init_filters: int = 32
    segresnet_out_channels: int = 2
    segresnet_blocks_down: Tuple[int, int, int, int] = (1, 2, 2, 4)
    segresnet_dsdepth: int = 1
    segresnet_upsample_mode: str = "deconv"

    # Branch usage for pCR head (confirmed by user: both branches)
    use_point_branch: bool = True
    use_label_branch: bool = True

    # Classifier head
    hidden_dim: int = 64
    dropout: float = 0.5

    # Intensity normalization
    clip_percentiles: Tuple[float, float] = (1.0, 99.0)
    log_channels: List[int] = field(default_factory=list)

    # Training
    batch_size: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 100
    patience: int = 20
    outer_folds: int = 5
    seed: int = 42
    device: str = "cuda"
    num_workers: int = 4
    pin_memory: bool = True

    # Augmentation (used by trainer_v2 + dataset)
    aug_flip_prob: float = 0.5
    aug_rotate_range: float = 0.1
    aug_scale_range: Tuple[float, float] = (0.9, 1.1)
    aug_intensity_shift: float = 0.05

    def __post_init__(self):
        self.data_root = Path(self.data_root)
        self.metadata_csv = Path(self.metadata_csv)
        self.output_dir = Path(self.output_dir)
        self.clinical_csv = self.metadata_csv
        if self.preprocessed_dir is not None:
            self.preprocessed_dir = Path(self.preprocessed_dir)
