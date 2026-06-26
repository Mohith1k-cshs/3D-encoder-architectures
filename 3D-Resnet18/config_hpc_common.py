"""GPU HPC configs for 3D ResNet-18 training from /common cache.

These configs are intentionally separate from the older ``config_hpc_*``
files, which were CPU-oriented and pointed at /scratch.  They use the
preprocessed 4-channel tensors already staged under
``/common/doutlab/Vision3D_models/preprocessed`` and train on the SLURM GPU
partition.
"""
from dataclasses import dataclass
from pathlib import Path

from config import Config


_ROOT = Path("/common/doutlab/Vision3D_models")


@dataclass
class HPCGPUConfigBase(Config):
    """Common GPU settings for variable-size full min-crop tensors."""

    metadata_csv: Path = _ROOT / "BreastDCEDL-main" / "BreastDCEDL_metadata_min_crop.csv"
    output_dir: Path = _ROOT / "3D-ResNet18" / "outputs_hpc_gpu"

    device: str = "cuda"
    num_workers: int = 4
    pin_memory: bool = True

    # Full 1 mm min-crop tensors are large and variable-Z; keep per-step batch
    # conservative for GPU memory. trainer_v2 uses grad accumulation internally.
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
class HPCGPUConfigISPY1(HPCGPUConfigBase):
    dataset: str = "spy1"
    data_root: Path = _ROOT / "BreastDCEDL_ISPY1_min_crop" / "BreastDCEDL_ISPY1_min_crop"
    preprocessed_dir: Path = _ROOT / "preprocessed" / "ispy1"
    output_dir: Path = _ROOT / "3D-ResNet18" / "outputs_hpc_gpu_ispy1"


@dataclass
class HPCGPUConfigISPY2(HPCGPUConfigBase):
    dataset: str = "spy2"
    data_root: Path = _ROOT / "BreastDCEDL_ISPY2_min_crop" / "BreastDCEDL_ISPY2_min_crop"
    preprocessed_dir: Path = _ROOT / "preprocessed" / "ispy2"
    output_dir: Path = _ROOT / "3D-ResNet18" / "outputs_hpc_gpu_ispy2"

    # Avoid DataLoader worker surprises on large cached tensors.
    num_workers: int = 2


@dataclass
class HPCGPUConfigDuke(HPCGPUConfigBase):
    dataset: str = "duke"

    data_root: Path = _ROOT / "BreastDCEDL_DUKE_min_crop"
    dce_dir: Path = _ROOT / "BreastDCEDL_DUKE_min_crop" / "crop_min_dce"
    mask_dir: Path = _ROOT / "MAMA_MIA_ALL_Tumor_Segmentations"
    duke_metadata_csv: Path = _ROOT / "BreastDCEDL-main" / "DUKE" / "BreastDCEDL_duke_metadata.csv"
    preprocessed_dir: Path = _ROOT / "preprocessed" / "duke"
    output_dir: Path = _ROOT / "3D-ResNet18" / "outputs_hpc_gpu_duke"

    # Duke cache is smaller, but dataset_duke metadata checks can be I/O-heavy.
    num_workers: int = 2

    def __post_init__(self):
        super().__post_init__()
        self.dce_dir = Path(self.dce_dir)
        self.mask_dir = Path(self.mask_dir)
        self.duke_metadata_csv = Path(self.duke_metadata_csv)
