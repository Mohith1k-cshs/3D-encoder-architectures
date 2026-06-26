"""Local config — ISPY-2, CPU training from preprocessed .pt cache."""
from dataclasses import dataclass
from pathlib import Path
from config import Config


@dataclass
class LocalConfigISPY2(Config):

    dataset: str = "spy2"

    data_root:    Path = Path("C:/Users/kanthamnenm/Downloads/BreastDCEDL_Min_crops"
                               "/BreastDCEDL_ISPY2_min_crop/BreastDCEDL_ISPY2_min_crop")
    metadata_csv: Path = Path("C:/Users/kanthamnenm/Projects/3D-encoder-architectures"
                               "/BreastDCEDL-main/BreastDCEDL_metadata_min_crop.csv")
    output_dir:   Path = Path("./outputs_local_ispy2")

    preprocessed_dir: Path = Path("./preprocessed/ispy2")

    device:      str  = "cpu"
    num_workers: int  = 0
    pin_memory:  bool = False
    batch_size:  int  = 1

    epochs:      int  = 100
    patience:    int  = 20
    outer_folds: int  = 5

    def __post_init__(self):
        super().__post_init__()
        self.preprocessed_dir = Path(self.preprocessed_dir)
