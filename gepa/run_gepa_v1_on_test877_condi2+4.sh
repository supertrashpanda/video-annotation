#!/usr/bin/env bash
set -eo pipefail

cd /home/ncems/587final/video-annotation
source /home/ncems/miniconda3/etc/profile.d/conda.sh
conda activate qwen_omni
export CUDA_VISIBLE_DEVICES=1

# Plan E: reuse Plan A's Gemini descriptions and Qwen settings for v1 only. (Completed for condi4.)
# Run only condi2 with the aligned Qwen descriptions and the shared v0 prompt.
base=../b_condi2+4/condi2
desc=../step1_test_data/describe_qwen2.5-omni-7b_test_ids.jsonl
out="$base/test877/v0"
prompt=../b_condi2+4/shared/douyin_label_v0.yaml
mkdir -p "$out"

sed -e "s|^  mutable_prompt: .*|  mutable_prompt: $prompt|" \
    -e "s|^  output_dir: outputs/classify_text.*|  output_dir: $out|" \
    config.yaml > "$out/config.yaml"

# Keep the previous log when resuming and read the latest run path.
python -u -m src.classify_text --backend omni --config "$out/config.yaml" \
    --descriptions "$desc" 2>&1 | tee -a "$out/classify.log"

run=$(awk '$1 == "Run" && $3 == "->" {path=$4} END {print path}' "$out/classify.log")

# Finish the v0 classification run before checking its result.
# Check the exact IDs and human labels that the evaluator will score.
python - "$desc" "$run" <<'PY'
import sys
from pathlib import Path
from src.common import load_config, read_jsonl
from src.evaluate import load_run

expected = {r["vid"]: r["human_label"] for r in read_jsonl(Path(sys.argv[1]))}
test_ids = set(Path("data/splits/test_ids.txt").read_text().split())
cfg = load_config()
run = Path(sys.argv[2])
actual = load_run(run, cfg, None).set_index("vid")["human_label"].to_dict()
print(f"{run.parents[2].name}: {len(actual)}/877 predictions")
if len(expected) != 877 or not expected.keys() <= test_ids or actual != expected:
    raise SystemExit("Scoring deferred. Check the IDs, labels and failure logs. Rerun this script to retry missing predictions.")
PY

# Score only the condi2 v0 baseline on the same 877 videos.
python -m src.evaluate "$run" --out-dir "$out" | tee "$out/evaluate.log"
grep -E '^(n =|accuracy |macro-F1 )' "$out/evaluate.log"
