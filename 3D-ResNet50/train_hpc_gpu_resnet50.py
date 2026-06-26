"""GPU HPC training entry point for 3D ResNet-50.

Runs 5-fold CV using trainer_v2.py and cached 4-channel tensors staged in:
  /common/doutlab/preprocessed/{ispy1,ispy2,duke}

Usage:
    python -u train_hpc_gpu_resnet50.py --dataset ispy1
    python -u train_hpc_gpu_resnet50.py --dataset ispy2
    python -u train_hpc_gpu_resnet50.py --dataset duke
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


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
        raise SystemExit("ERROR: CUDA is not available. This job must run on a GPU node.")
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    cfg.device = "cuda"


def run_ispy1():
    from config_hpc_common_resnet50 import HPCGPUConfigISPY1ResNet50

    import model_50 as _m50
    sys.modules["model"] = _m50
    sys.modules.pop("dataset", None)
    from trainer_v2 import run_stratified_cv

    cfg = HPCGPUConfigISPY1ResNet50()
    cfg.batch_size = 1
    cfg.BATCH_SIZE = 1
    _check_cache(cfg, "ISPY-1")
    _check_cuda(cfg)
    print("\n=== Training ISPY-1 ResNet50 (HPC GPU, cached tensors) ===")
    run_stratified_cv(cfg)


def run_ispy2():
    from config_hpc_common_resnet50 import HPCGPUConfigISPY2ResNet50

    import model_50 as _m50
    sys.modules["model"] = _m50
    sys.modules.pop("dataset", None)
    from trainer_v2 import run_stratified_cv

    cfg = HPCGPUConfigISPY2ResNet50()
    cfg.batch_size = 1
    cfg.BATCH_SIZE = 1
    _check_cache(cfg, "ISPY-2")
    _check_cuda(cfg)
    print("\n=== Training ISPY-2 ResNet50 (HPC GPU, cached tensors) ===")
    run_stratified_cv(cfg)


def run_duke():
    import dataset_duke as _dataset_duke
    import model_50 as _m50

    # trainer_v2 imports from module name "dataset" / "model"
    sys.modules["dataset"] = _dataset_duke
    sys.modules["model"] = _m50

    from config_hpc_common_resnet50 import HPCGPUConfigDukeResNet50
    from trainer_v2 import run_stratified_cv

    cfg = HPCGPUConfigDukeResNet50()
    cfg.batch_size = 1
    cfg.BATCH_SIZE = 1
    _check_cache(cfg, "Duke")
    _check_cuda(cfg)
    print("\n=== Training Duke ResNet50 (HPC GPU, cached tensors) ===")
    run_stratified_cv(cfg)


RUNNERS = {
    "ispy1": run_ispy1,
    "ispy2": run_ispy2,
    "duke": run_duke,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(RUNNERS), required=True)
    args = parser.parse_args()
    RUNNERS[args.dataset]()
