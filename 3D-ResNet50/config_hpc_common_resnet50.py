"""GPU HPC configs for 3D ResNet-50 training from /common cache.

Uses preprocessed 4-channel tensors already staged under:
  /common/doutlab/preprocessed/{ispy1,ispy2,duke}
"""
from dataclasses import dataclass
from pathlib import Path

from config import Config


_ROOT = Path("/common/doutlab/Vision3D_models")
# NOTE: Verified on HPC (2026-06-10): cache exists under
# /common/doutlab/Vision3D_models/preprocessed, not /common/doutlab/preprocessed.
_CACHE_ROOT = _ROOT / "preprocessed"


@dataclass
class HPCGPUConfigBaseResNet50(Config):
    """Common GPU settings for variable-size full min-crop tensors."""

    metadata_csv: Path = _ROOT / "BreastDCEDL-main" / "BreastDCEDL_metadata_min_crop.csv"
    output_dir: Path = _ROOT / "3D-ResNet50" / "outputs_hpc_gpu"

    # ResNet50-specific dims
    embedding_dim: int = 2048
    hidden_dim: int = 512

    device: str = "cuda"
    num_workers: int = 4
    pin_memory: bool = True

    # Full 1 mm min-crop tensors are large and variable-Z.
    batch_size: int = 1

    epochs: int = 100
    patience: int = 20
    outer_folds: int = 5

    def __post_init__(self):
        super().__post_init__()
        self.metadata_csv = Path(self.metadata_csv)
        self.output_dir = Path(self.output_dir)
        self.preprocessed_dir = Path(self.preprocessed_dir)


@dataclass
class HPCGPUConfigISPY1ResNet50(HPCGPUConfigBaseResNet50):
    dataset: str = "spy1"
    data_root: Path = _ROOT / "BreastDCEDL_ISPY1_min_crop" / "BreastDCEDL_ISPY1_min_crop"
    preprocessed_dir: Path = _CACHE_ROOT / "ispy1"
    output_dir: Path = _ROOT / "3D-ResNet50" / "outputs_hpc_gpu_ispy1"


@dataclass
class HPCGPUConfigISPY2ResNet50(HPCGPUConfigBaseResNet50):
    dataset: str = "spy2"
    data_root: Path = _ROOT / "BreastDCEDL_ISPY2_min_crop" / "BreastDCEDL_ISPY2_min_crop"
    preprocessed_dir: Path = _CACHE_ROOT / "ispy2"
    output_dir: Path = _ROOT / "3D-ResNet50" / "outputs_hpc_gpu_ispy2"

    # Avoid DataLoader worker surprises on large cached tensors.
    num_workers: int = 2


@dataclass
class HPCGPUConfigDukeResNet50(HPCGPUConfigBaseResNet50):
    dataset: str = "duke"

    data_root: Path = _ROOT / "BreastDCEDL_DUKE_min_crop"
    dce_dir: Path = _ROOT / "BreastDCEDL_DUKE_min_crop" / "crop_min_dce"
    mask_dir: Path = _ROOT / "MAMA_MIA_ALL_Tumor_Segmentations"
    duke_metadata_csv: Path = _ROOT / "BreastDCEDL-main" / "DUKE" / "BreastDCEDL_duke_metadata.csv"
    preprocessed_dir: Path = _CACHE_ROOT / "duke"
    output_dir: Path = _ROOT / "3D-ResNet50" / "outputs_hpc_gpu_duke"

    num_workers: int = 2

    def __post_init__(self):
        super().__post_init__()
        self.dce_dir = Path(self.dce_dir)
        self.mask_dir = Path(self.mask_dir)
        self.duke_metadata_csv = Path(self.duke_metadata_csv)
