#!/bin/bash
# Qwen2.5-Omni on a GPU machine without Slurm (e.g. Jetstream): single step, then both
# steps of the two-step pipeline, on the same videos. Run from the repository root:
#
#   IDS=data/splits/pilot20_ids.txt LIMIT=3 bash scripts/run_omni.sh
#   nohup env IDS=data/splits/dev_ids.txt bash scripts/run_omni.sh > logs/omni_$(date +%m%d_%H%M).log 2>&1 &
#
# MODEL overrides omni.model_path in config.yaml. Each step resumes if re-run.
set -euo pipefail
IDS=${IDS:-data/splits/pilot20_ids.txt}
ARGS=(--backend omni --ids "$IDS")
[ -n "${LIMIT:-}" ] && ARGS+=(--limit "$LIMIT")
[ -n "${MODEL:-}" ] && ARGS+=(--model-path "$MODEL")
[ -n "${CONFIG:-}" ] && ARGS+=(--config "$CONFIG")
mkdir -p logs
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv || true

echo "[$(date +%T)] single step: video + title -> label"
${PY:-python} -u -m src.classify_video "${ARGS[@]}"

echo "[$(date +%T)] two-step, step 1: video -> description"
${PY:-python} -u -m src.describe_video "${ARGS[@]}" | tee logs/_describe_last.log
DESC=$(grep -oE "^Run [0-9a-f]{8}" logs/_describe_last.log | head -1 | cut -d' ' -f2)

echo "[$(date +%T)] two-step, step 2: description + title -> label (descriptions $DESC)"
${PY:-python} -u -m src.classify_text "${ARGS[@]}" --descriptions "$DESC"
echo "[$(date +%T)] done. Evaluate with: python -m src.evaluate <run_id> --ids $IDS"
