#!/bin/bash
#SBATCH --job-name=mamba_gpu
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --exclude=esplhpc-cp080,esplhpc-cp090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --output=/common/doutlab/Vision3D_models/MambaVision/logs/mamba_%x_%j.out
#SBATCH --error=/common/doutlab/Vision3D_models/MambaVision/logs/mamba_%x_%j.err

set -euo pipefail

DATASET="${1:?Usage: sbatch run_hpc_gpu_mamba.slurm spy1|duke}"
ROOT="/common/doutlab/Vision3D_models"
WORKDIR="${ROOT}/MambaVision"

mkdir -p "${WORKDIR}/logs"

echo "=== MambaVision-L2 3D GPU HPC Training ==="
echo "Dataset: ${DATASET}"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not_set}"
echo

module purge
module load anaconda3/2022.05
module load gcc11/11.3.0
module load cuda12.4/toolkit/12.4.1
source /apps/anaconda3/2022.05/etc/profile.d/conda.sh
unset PYTHONPATH
unset PYTHONHOME
conda activate /home/kanthamnenm/.conda/envs/ml-gpu

export CUDA_HOME=/cm/shared/apps/cuda12.4/toolkit/12.4.1
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

# Reduce CUDA allocator fragmentation risk on long 3D runs.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "${WORKDIR}"

echo "=== GPU ==="
nvidia-smi
echo

echo "=== Python environment ==="
which python
python --version
python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda", torch.cuda.is_available())
print("device_count", torch.cuda.device_count())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
PY
echo

echo "=== Installing/verifying Python dependencies ==="
python -m pip install --quiet --upgrade nibabel pandas scikit-learn monai matplotlib scipy timm einops
echo "=== Verifying mamba_ssm dependency (pre-installed) ==="
python - <<'PY'
import monai, nibabel, pandas, sklearn, scipy, torch, timm, einops
import mamba_ssm
print("mamba_ssm", mamba_ssm.__version__)
print("monai", monai.__version__)
print("nibabel", nibabel.__version__)
print("pandas", pandas.__version__)
print("sklearn", sklearn.__version__)
print("scipy", scipy.__version__)
print("timm", timm.__version__)
print("einops", einops.__version__)
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
PY

python - <<'PY'
import torch
print("cuda_ready", torch.cuda.is_available())
PY
echo

echo "=== Starting MambaVision-L2 3D Training ==="
echo "Dataset: ${DATASET}"
PYTHONUNBUFFERED=1 python -u train.py --dataset "${DATASET}"