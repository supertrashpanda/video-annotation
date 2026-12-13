#!/bin/bash
# Step 2 of the two-step pipeline with a local text-only model (text_lm backend), on a CPU node.
# Usage (from the repository root):
#   sbatch --export=ALL,DESC=<describe run_id>,IDS=data/splits/pilot20_ids.txt,MODEL=/path/to/Qwen3-8B \
#          slurm/classify_text_open_cpu.slurm
#SBATCH --job-name=cls_text_open
#SBATCH --partition=basic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
: "${DESC:?set DESC to the describe run_id}"
PY=${PY:-python}
ARGS=(--backend text_lm --descriptions "$DESC")
[ -n "${IDS:-}" ] && ARGS+=(--ids "$IDS")
[ -n "${MODEL:-}" ] && ARGS+=(--model-path "$MODEL")
lscpu | grep "Model name"
$PY -u -m src.classify_text "${ARGS[@]}"
