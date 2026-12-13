#!/bin/bash
#SBATCH --account=open
#SBATCH --partition=standard
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --job-name=omni7b_test
#SBATCH --output=job_%j.log

# Usage (from the repo root on Roar, in a fresh shell with no conda env active):
#   sbatch slurm/run_omni_test.sh              # first 5 pilot videos
#   LIMIT=20 sbatch slurm/run_omni_test.sh     # all 20 pilot videos
echo "[$(date +%T)] job started on $(hostname)"
module load cuda/12.6.3
module load miniforge/25.3.0-3
source activate qwen_env
echo "[$(date +%T)] python=$(which python)"
nvidia-smi --query-gpu=name,memory.total --format=csv

cd /storage/work/ykl5847/video-annotation
export HF_HUB_OFFLINE=1          # compute nodes may have no internet; use the local model copy
python -u -m src.classify_video --backend omni --model-path /storage/work/ykl5847/Qwen2.5-Omni-7B \
  --ids data/splits/pilot20_ids.txt --limit "${LIMIT:-5}"
echo "[$(date +%T)] done"
