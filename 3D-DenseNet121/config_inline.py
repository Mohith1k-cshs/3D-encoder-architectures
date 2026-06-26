"""GPU HPC configs for 3D DenseNet-121 training from /common cache.

Contains the base Config class (from 3D-ResNet18/config.py) plus HPC-specific
dataclasses that inherit from it.  Runs from /common/doutlab/Vision3D_models/3D-DenseNet121/.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple


_ROOT = Path("/common/doutlab/Vision3D_models")


@dataclass
class Config:
    # ── Data paths ────────────────────────────────────────────────
    data_root: Path = _ROOT / "BreastDCEDL_ISPY1_min_crop" / "BreastDCEDL_ISPY1_min_crop"
    metadata_csv: Path = _ROOT / "BreastDCEDL-main" / "BreastDCEDL_metadata_min_crop.csv"
    output_dir: Path = _ROOT / "3D-DenseNet121" / "outputs_hpc_gpu"
    preprocessed_dir: Path = None
    clinical_csv: Path = _ROOT / "BreastDCEDL-main" / "BreastDCEDL_metadata_min_crop.csv"
    annotation_xlsx: Path = Path("./dummy_unused.xlsx")

    # ── Dataset variant ──────────────────────────────────────────
    dataset: str = "spy1"           # "spy1" (ISPY1) or "spy2" (ISPY2)

    # ── FTV ───────────────────────────────────────────────────────
    ftv_threshold: float = 70.0     # percent early enhancement for FTV

    # ── Model ───────────────────────────────────────────────────
    n_input_channels: int = 4       # pre, early post, late post, FTV mask
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    embedding_dim: int = 1024        # DenseNet121 embedding
    hidden_dim:    int = 128

    # ── Intensity normalization ───────────────────────────────────
    clip_percentiles: Tuple[float, float] = (1.0, 99.0)
    log_channels: List[int] = field(default_factory=list)

    # ── Training ─────────────────────────────────────────────────
    batch_size: int = 1
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    epochs: int = 100
    patience: int = 20
    seed: int = 42

    # ── Sampler ──────────────────────────────────────────────────
    outer_folds: int = 5

    # ── Augmentation ──────────────────────────────────────────────
    aug_flip_prob: float = 0.3
    aug_rotate_range: float = 0.15
    aug_scale_range: Tuple[float, float] = (0.9, 1.1)
    aug_intensity_shift: float = 0.15

    # ── Hardware ─────────────────────────────────────────────────
    device: str = "cuda"
    num_workers: int = 4
    pin_memory: bool = True

    # ── Classifier head ───────────────────────────────────────────
    dropout: float = 0.3


@dataclass
class HPCGPUConfigBase(Config):
    """Common GPU settings for variable-size full min-crop tensors."""

    output_dir: Path = _ROOT / "3D-DenseNet121" / "outputs_hpc_gpu"
    device: str = "cuda"
    num_workers: int = 4
    pin_memory: bool = True
    batch_size: int = 1
    epochs: int = 100
    patience: int = 20
    outer_folds: int = 5

    def __post_init__(self):
        self.output_dir = Path(self.output_dir)
        if self.preprocessed_dir:
            self.preprocessed_dir = Path(self.preprocessed_dir)


@dataclass
class HPCGPUConfigISPY1(HPCGPUConfigBase):
    dataset: str = "spy1"
    data_root: Path = _ROOT / "BreastDCEDL_ISPY1_min_crop" / "BreastDCEDL_ISPY1_min_crop"
    preprocessed_dir: Path = _ROOT / "preprocessed" / "ispy1"
    output_dir: Path = _ROOT / "3D-DenseNet121" / "outputs_hpc_gpu_ispy1"


@dataclass
class HPCGPUConfigISPY2(HPCGPUConfigBase):
    dataset: str = "spy2"
    data_root: Path = _ROOT / "BreastDCEDL_ISPY2_min_crop" / "BreastDCEDL_ISPY2_min_crop"
    preprocessed_dir: Path = _ROOT / "preprocessed" / "ispy2"
    output_dir: Path = _ROOT / "3D-DenseNet121" / "outputs_hpc_gpu_ispy2"
    num_workers: int = 2


@dataclass
class HPCGPUConfigDuke(HPCGPUConfigBase):
    dataset: str = "duke"
    data_root: Path = _ROOT / "BreastDCEDL_DUKE_min_crop"
    dce_dir: Path = _ROOT / "BreastDCEDL_DUKE_min_crop" / "crop_min_dce"
    mask_dir: Path = _ROOT / "MAMA_MIA_ALL_Tumor_Segmentations"
    duke_metadata_csv: Path = _ROOT / "BreastDCEDL-main" / "DUKE" / "BreastDCEDL_duke_metadata.csv"
    preprocessed_dir: Path = _ROOT / "preprocessed" / "duke"
    output_dir: Path = _ROOT / "3D-DenseNet121" / "outputs_hpc_gpu_duke"
    num_workers: int = 2

    def __post_init__(self):
        super().__post_init__()
        self.dce_dir = Path(self.dce_dir)
        self.mask_dir = Path(self.mask_dir)
        self.duke_metadata_csv = Path(self.duke_metadata_csv)