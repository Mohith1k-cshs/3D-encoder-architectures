"""Train 3D ResNet-18 on ISPY1 using DGX ISPY1 config."""
from config_dgx_ispy1 import DGXConfigISPY1 as Config
from trainer_v2 import run_stratified_cv

if __name__ == "__main__":
    cfg = Config()
    run_stratified_cv(cfg)
