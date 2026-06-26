"""Base configuration for nn-UNetV2-style pCR classification training.

This architecture consumes the same 4-channel cached tensors as the other
classifiers:
  Ch0=pre, Ch1=early, Ch2=late, Ch3=FTV mask.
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
    output_dir: Path = Path("./breastdcel_nnunetv2_outputs")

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

    # nn-UNetV2-like backbone settings (MONAI DynUNet)
    spatial_dims: int = 3
    nnunet_filters: Tuple[int, int, int, int] = (32, 64, 128, 256)
    nnunet_out_channels: int = 32
    nnunet_kernel_size: Tuple[Tuple[int, int, int], ...] = (
        (3, 3, 3),
        (3, 3, 3),
        (3, 3, 3),
        (3, 3, 3),
    )
    nnunet_strides: Tuple[Tuple[int, int, int], ...] = (
        (1, 1, 1),
        (2, 2, 2),
        (2, 2, 2),
        (2, 2, 2),
    )
    nnunet_deep_supervision: bool = False
    nnunet_res_block: bool = True

    # Optional pretrained checkpoint for model.py loader
    pretrained_model: Path = None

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
        if self.pretrained_model is not None:
            self.pretrained_model = Path(self.pretrained_model)
