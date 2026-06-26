"""GPU HPC training entry point for 3D SegResNetDS2.

Runs 5-fold CV using trainer_v2.py and cached 4-channel tensors staged in:
  /common/doutlab/Vision3D_models/preprocessed/{ispy1,ispy2,duke}

Usage:
    python -u train_hpc_gpu_segresnetds2.py --dataset ispy1
    python -u train_hpc_gpu_segresnetds2.py --dataset ispy2
    python -u train_hpc_gpu_segresnetds2.py --dataset duke
"""
import argparse
import os
import sys
from pathlib import Path

import torch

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
    print(f"  Torch: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    print(f"  CUDA device count: {torch.cuda.device_count()}")
    if not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA is not available. This job must run on a GPU node.")
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    cfg.device = "cuda"


def _run_with_oom_fallback(cfg, run_fn, min_batch_size: int = 1):
    """
    Attempt training with requested batch size, auto-reducing on CUDA OOM.

    This preserves the requested batch_size=8 target while allowing the run to
    proceed on large full-volume tensors if memory is insufficient.
    """
    current_bs = int(getattr(cfg, "batch_size", 8))
    if current_bs < min_batch_size:
        current_bs = min_batch_size

    while True:
        cfg.batch_size = current_bs
        cfg.BATCH_SIZE = current_bs
        print(f"\n=== Launch attempt with batch_size={current_bs} ===")

        try:
            return run_fn(cfg)
        except RuntimeError as exc:
            msg = str(exc).lower()
            is_oom = (
                "out of memory" in msg
                or "cuda error: out of memory" in msg
                or "cudnn_status_not_supported" in msg
            )

            if (not is_oom) or current_bs <= min_batch_size:
                raise

            next_bs = max(min_batch_size, current_bs // 2)
            print(
                "\nWARNING: CUDA OOM encountered at "
                f"batch_size={current_bs}; retrying with batch_size={next_bs}."
            )
            torch.cuda.empty_cache()
            current_bs = next_bs


def run_ispy1():
    from config_hpc_common_segresnetds2 import HPCGPUConfigISPY1SegResNetDS2

    sys.modules.pop("dataset", None)
    from trainer_v2 import run_stratified_cv

    cfg = HPCGPUConfigISPY1SegResNetDS2()
    _check_cache(cfg, "ISPY-1")
    _check_cuda(cfg)
    print("\n=== Training ISPY-1 SegResNetDS2 (HPC GPU, cached tensors) ===")
    _run_with_oom_fallback(cfg, run_stratified_cv)


def run_ispy2():
    from config_hpc_common_segresnetds2 import HPCGPUConfigISPY2SegResNetDS2

    sys.modules.pop("dataset", None)
    from trainer_v2 import run_stratified_cv

    cfg = HPCGPUConfigISPY2SegResNetDS2()
    _check_cache(cfg, "ISPY-2")
    _check_cuda(cfg)
    print("\n=== Training ISPY-2 SegResNetDS2 (HPC GPU, cached tensors) ===")
    _run_with_oom_fallback(cfg, run_stratified_cv)


def run_duke():
    import dataset_duke as _dataset_duke

    # trainer_v2 imports from module name "dataset"
    sys.modules["dataset"] = _dataset_duke

    from config_hpc_common_segresnetds2 import HPCGPUConfigDukeSegResNetDS2
    from trainer_v2 import run_stratified_cv

    cfg = HPCGPUConfigDukeSegResNetDS2()
    _check_cache(cfg, "Duke")
    _check_cuda(cfg)
    print("\n=== Training Duke SegResNetDS2 (HPC GPU, cached tensors) ===")
    _run_with_oom_fallback(cfg, run_stratified_cv)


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
