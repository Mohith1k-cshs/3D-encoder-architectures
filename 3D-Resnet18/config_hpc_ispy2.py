"""HPC config — ISPY-2, CPU training from preprocessed .pt cache."""
from dataclasses import dataclass
from pathlib import Path
from config import Config


@dataclass
class HPCConfigISPY2(Config):

    dataset: str = "spy2"

    data_root:    Path = Path("/scratch/kanthamnenm/3D-encoder-architectures/3D-Resnet18/preprocessed/ispy2")
    metadata_csv: Path = Path("/scratch/kanthamnenm/3D-encoder-architectures/BreastDCEDL-main/BreastDCEDL_metadata_min_crop.csv")
    output_dir:   Path = Path("/scratch/kanthamnenm/3D-encoder-architectures/3D-Resnet18/outputs_hpc_ispy2")

    preprocessed_dir: Path = Path("/scratch/kanthamnenm/3D-encoder-architectures/3D-Resnet18/preprocessed/ispy2")

    device:      str  = "cpu"
    num_workers: int  = 0
    pin_memory:  bool = False
    batch_size:  int  = 2

    epochs:      int  = 100
    patience:    int  = 20
    outer_folds: int  = 5

    def __post_init__(self):
        super().__post_init__()
        self.preprocessed_dir = Path(self.preprocessed_dir)
