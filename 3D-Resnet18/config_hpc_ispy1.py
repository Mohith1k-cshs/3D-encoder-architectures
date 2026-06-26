"""HPC config — ISPY-1, CPU training from preprocessed .pt cache."""
from dataclasses import dataclass
from pathlib import Path
from config import Config

_HPC = "/scratch/kanthamnenm/3D-encoder-architectures"


@dataclass
class HPCConfigISPY1(Config):

    dataset: str = "spy1"

    data_root:    Path = Path(f"{_HPC}/3D-Resnet18/preprocessed/ispy1")
    metadata_csv: Path = Path(f"{_HPC}/BreastDCEDL-main/BreastDCEDL_metadata_min_crop.csv")
    output_dir:   Path = Path(f"{_HPC}/3D-Resnet18/outputs_hpc_ispy1")

    preprocessed_dir: Path = Path(f"{_HPC}/3D-Resnet18/preprocessed/ispy1")

    device:      str  = "cpu"
    num_workers: int  = 4
    pin_memory:  bool = False
    batch_size:  int  = 2

    epochs:      int  = 100
    patience:    int  = 20
    outer_folds: int  = 5

    def __post_init__(self):
        super().__post_init__()
        self.preprocessed_dir = Path(self.preprocessed_dir)
