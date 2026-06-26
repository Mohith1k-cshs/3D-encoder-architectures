"""Local config — Duke, CPU training from preprocessed .pt cache."""
from dataclasses import dataclass
from pathlib import Path
from config import Config


@dataclass
class LocalConfigDuke(Config):

    dataset: str = "duke"

    data_root:         Path = Path("C:/Users/kanthamnenm/Downloads/BreastDCEDL_Min_crops"
                                    "/BreastDCEDL_DUKE_min_crop/BreastDCEDL_DUKE_min_crop")
    dce_dir:           Path = Path("C:/Users/kanthamnenm/Downloads/BreastDCEDL_Min_crops"
                                    "/BreastDCEDL_DUKE_min_crop/BreastDCEDL_DUKE_min_crop"
                                    "/crop_min_dce")
    mask_dir:          Path = Path("C:/Users/kanthamnenm/Downloads"
                                    "/MAMA_MIA_ALL_Tumor_Segmentations")
    metadata_csv:      Path = Path("C:/Users/kanthamnenm/Projects/3D-encoder-architectures"
                                    "/BreastDCEDL-main/BreastDCEDL_metadata_min_crop.csv")
    duke_metadata_csv: Path = Path("C:/Users/kanthamnenm/Projects/3D-encoder-architectures"
                                    "/BreastDCEDL-main/DUKE/BreastDCEDL_duke_metadata.csv")
    output_dir:        Path = Path("./outputs_local_duke")

    preprocessed_dir: Path = Path("./preprocessed/duke")

    device:      str  = "cpu"
    num_workers: int  = 0
    pin_memory:  bool = False
    batch_size:  int  = 1

    epochs:      int  = 100
    patience:    int  = 20
    outer_folds: int  = 5

    def __post_init__(self):
        super().__post_init__()
        self.dce_dir           = Path(self.dce_dir)
        self.mask_dir          = Path(self.mask_dir)
        self.duke_metadata_csv = Path(self.duke_metadata_csv)
        self.preprocessed_dir  = Path(self.preprocessed_dir)
