"""
GPU HPC configs for Swin-Transformer training from /common/doutlab/Vision3D_models cache.

Uses the preprocessed 4-channel .pt tensors already staged under
/common/doutlab/Vision3D_models/ and trains on the SLURM GPU partition.
"""
try:
    from dataclasses import dataclass, field
except ImportError:  # very old Python fallback (e.g., Python 3.6)
    def dataclass(cls=None, **kwargs):
        def wrap(c):
            return c
        return wrap if cls is None else cls

    def field(default=None):
        return default
from pathlib import Path

_ROOT = Path("/common/doutlab/Vision3D_models")

# ── CFG compatibility ─────────────────────────────────────────────────────────
# model.py does `from config import CFG` and accesses CFG.PRETRAINED_URL / CFG.OUTPUT_DIR.
# Provide a minimal CFG object so the import chain succeeds.
PRETRAINED_URL = (
    "https://github.com/Project-MONAI/"
    "MONAI-extra-test-data/releases/download/"
    "0.8.1/ssl_pretrained_weights.pth"
)

# Re-export PRETRAINED_URL under the CFG attribute name model.py expects
class CFG:
    PRETRAINED_URL = PRETRAINED_URL
    OUTPUT_DIR = str(_ROOT / "Swin-Transformer" / "pretrained")


# Backward-compatible alias for modules importing `from config import Config`.
Config = CFG


@dataclass
class HPCSwinBase:
    """Base GPU settings for variable-size full min-crop tensors."""

    # Metadata / output
    metadata_csv: Path = _ROOT / "BreastDCEDL-main" / "BreastDCEDL_metadata_min_crop.csv"
    output_dir: Path = _ROOT / "Swin-Transformer" / "outputs_hpc_gpu"

    # Hardware
    device: str = "cuda"
    num_workers: int = 2
    pin_memory: bool = True

    # Keep per-step batch conservative for large variable-Z tensors.
    # Effective batch size is controlled by shared profile accumulation.
    batch_size: int = 1

    # Training
    epochs: int = 100
    patience: int = 20
    outer_folds: int = 5

    # Focal loss
    FOCAL_GAMMA: float = 2.0

    # Paths (filled in subclass __post_init__)
    preprocessed_dir: Path = field(default=None)

    def __post_init__(self):
        self.metadata_csv = Path(self.metadata_csv)
        self.output_dir = Path(self.output_dir)
        if self.preprocessed_dir:
            self.preprocessed_dir = Path(self.preprocessed_dir)


@dataclass
class HPCSwinISPY1(HPCSwinBase):
    dataset: str = "spy1"
    preprocessed_dir: Path = _ROOT / "preprocessed" / "ispy1"
    output_dir: Path = _ROOT / "Swin-Transformer" / "outputs_hpc_gpu_ispy1"


@dataclass
class HPCSwinISPY2(HPCSwinBase):
    dataset: str = "spy2"
    preprocessed_dir: Path = _ROOT / "preprocessed" / "ispy2"
    output_dir: Path = _ROOT / "Swin-Transformer" / "outputs_hpc_gpu_ispy2"


@dataclass
class HPCSwinDuke(HPCSwinBase):
    dataset: str = "duke"

    # Duke uses dataset_duke for label loading (MAMA-MIA mask presence check)
    data_root: Path = _ROOT / "BreastDCEDL_DUKE_min_crop"
    dce_dir: Path = _ROOT / "BreastDCEDL_DUKE_min_crop" / "crop_min_dce"
    mask_dir: Path = _ROOT / "MAMA_MIA_ALL_Tumor_Segmentations"
    duke_metadata_csv: Path = _ROOT / "BreastDCEDL-main" / "DUKE" / "BreastDCEDL_duke_metadata.csv"

    preprocessed_dir: Path = _ROOT / "preprocessed" / "duke"
    output_dir: Path = _ROOT / "Swin-Transformer" / "outputs_hpc_gpu_duke"

    def __post_init__(self):
        super().__post_init__()
        self.dce_dir = Path(self.dce_dir)
        self.mask_dir = Path(self.mask_dir)
        self.duke_metadata_csv = Path(self.duke_metadata_csv)
