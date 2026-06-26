"""HPC GPU configs for 3D FastViT-MA36 training from /common cache.

Uses preprocessed 4-channel tensors staged under
/common/doutlab/Vision3D_models/preprocessed/{ispy1,ispy2,duke}
and trains on the SLURM GPU partition.
"""
from dataclasses import dataclass
from pathlib import Path

from config import Config


_ROOT = Path("/common/doutlab/Vision3D_models")


@dataclass
class HPCFastViTConfigBase(Config):
    """Common GPU settings for FastViT-MA36 on variable-size full min-crop tensors."""

    metadata_csv: Path = _ROOT / "BreastDCEDL-main" / "BreastDCEDL_metadata_min_crop.csv"
    output_dir: Path = _ROOT / "3D-FastViT-MA36" / "outputs_hpc_gpu"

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
        if self.preprocessed_dir is not None:
            self.preprocessed_dir = Path(self.preprocessed_dir)


@dataclass
class HPCFastViTConfigISPY1(HPCFastViTConfigBase):
    dataset: str = "spy1"
    data_root: Path = _ROOT / "BreastDCEDL_ISPY1_min_crop" / "BreastDCEDL_ISPY1_min_crop"
    preprocessed_dir: Path = _ROOT / "preprocessed" / "ispy1"
    output_dir: Path = _ROOT / "3D-FastViT-MA36" / "outputs_hpc_gpu_ispy1"


@dataclass
class HPCFastViTConfigISPY2(HPCFastViTConfigBase):
    dataset: str = "spy2"
    data_root: Path = _ROOT / "BreastDCEDL_ISPY2_min_crop" / "BreastDCEDL_ISPY2_min_crop"
    preprocessed_dir: Path = _ROOT / "preprocessed" / "ispy2"
    output_dir: Path = _ROOT / "3D-FastViT-MA36" / "outputs_hpc_gpu_ispy2"

    # Avoid DataLoader worker surprises on large cached tensors.
    # Set to 0 to eliminate /dev/shm worker IPC, which exhausts shm on HPC nodes
    # when large 3D MRI volumes (50-200 GB/batch) are shared across workers.
    num_workers: int = 0


@dataclass
class HPCFastViTConfigDuke(HPCFastViTConfigBase):
    dataset: str = "duke"

    data_root: Path = _ROOT / "BreastDCEDL_DUKE_min_crop"
    dce_dir: Path = _ROOT / "BreastDCEDL_DUKE_min_crop" / "crop_min_dce"
    mask_dir: Path = _ROOT / "MAMA_MIA_ALL_Tumor_Segmentations"
    duke_metadata_csv: Path = _ROOT / "BreastDCEDL-main" / "DUKE" / "BreastDCEDL_duke_metadata.csv"
    preprocessed_dir: Path = _ROOT / "preprocessed" / "duke"
    output_dir: Path = _ROOT / "3D-FastViT-MA36" / "outputs_hpc_gpu_duke"

    # Duke cache is smaller, but dataset_duke metadata checks can be I/O-heavy.
    num_workers: int = 2

    def __post_init__(self):
        super().__post_init__()
        self.dce_dir = Path(self.dce_dir)
        self.mask_dir = Path(self.mask_dir)
        self.duke_metadata_csv = Path(self.duke_metadata_csv)
