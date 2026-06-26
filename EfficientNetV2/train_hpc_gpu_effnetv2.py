"""GPU HPC training entry point for 3D EfficientNetV2-S.

Runs 5-fold CV using trainer.py and the cached 4-channel tensors staged in
/common/doutlab/Vision3D_models/preprocessed/{ispy1,ispy2,duke}.

Uses the 3D EfficientNetV2-S model (effnetv2_model.py).

Usage:
    python -u train_hpc_gpu_effnetv2.py --dataset ispy1
    python -u train_hpc_gpu_effnetv2.py --dataset ispy2
    python -u train_hpc_gpu_effnetv2.py --dataset duke
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")


def _check_cache(cfg, label: str):
    cache = Path(cfg.preprocessed_dir)
    if not cache.exists():
        raise SystemExit(f"ERROR [{label}]: cache dir not found: {cache}")
    n = sum(1 for _ in cache.glob("*.pt"))
    if n == 0:
        raise SystemExit(f"ERROR [{label}]: no .pt files in {cache}")
    print(f"  Cache: {n} .pt files found in {cache}")


def _check_cuda(cfg):
    import torch

    print(f"  Torch: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    print(f"  CUDA device count: {torch.cuda.device_count()}")
    if not torch.cuda.is_available():
        raise SystemExit(
            "ERROR: CUDA is not available. This job must run on a GPU node."
        )
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    cfg.device = "cuda"


def run_ispy1():
    # Patch model before trainer.py import
    import effnetv2_model as _effnetv2_model
    sys.modules["model"] = _effnetv2_model

    sys.modules.pop("dataset", None)
    from trainer import run_stratified_cv

    from config_hpc_effnetv2 import HPCEffNetV2ConfigISPY1
    cfg = HPCEffNetV2ConfigISPY1()
    _check_cache(cfg, "ISPY-1")
    _check_cuda(cfg)
    print("\n=== Training ISPY-1 EfficientNetV2-S (HPC GPU, cached tensors) ===")
    run_stratified_cv(cfg)


def run_ispy2():
    import effnetv2_model as _effnetv2_model
    sys.modules["model"] = _effnetv2_model

    sys.modules.pop("dataset", None)
    from trainer import run_stratified_cv

    from config_hpc_effnetv2 import HPCEffNetV2ConfigISPY2
    cfg = HPCEffNetV2ConfigISPY2()
    _check_cache(cfg, "ISPY-2")
    _check_cuda(cfg)
    print("\n=== Training ISPY-2 EfficientNetV2-S (HPC GPU, cached tensors) ===")
    run_stratified_cv(cfg)


def run_duke():
    import dataset_duke as _dataset_duke
    sys.modules["dataset"] = _dataset_duke

    import effnetv2_model as _effnetv2_model
    sys.modules["model"] = _effnetv2_model

    from config_hpc_effnetv2 import HPCEffNetV2ConfigDuke
    from trainer import run_stratified_cv

    cfg = HPCEffNetV2ConfigDuke()
    _check_cache(cfg, "Duke")
    _check_cuda(cfg)
    print("\n=== Training Duke EfficientNetV2-S (HPC GPU, cached tensors) ===")
    run_stratified_cv(cfg)


RUNNERS = {
    "ispy1": run_ispy1,
    "ispy2": run_ispy2,
    "duke":  run_duke,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=sorted(RUNNERS), required=True
    )
    args = parser.parse_args()
    RUNNERS[args.dataset]()
