set -eo pipefail

cd /home/ncems/587final/video-annotation
source /home/ncems/miniconda3/etc/profile.d/conda.sh
conda activate qwen_omni

export CUDA_VISIBLE_DEVICES=1

# Plan E: use the split, schedule and seed prompt prepared in shared.
root=/home/ncems/587final/b_condi2+4
shared="$root/shared"
for c in condi2 condi4; do
    base="$root/$c"
    out="$base/dev319_gepa_opt_classify_text"

    # Plan A: Run 20 paired GEPA iterations.
    # Plan E: the shared schedule sets 36 rounds of 6 videos.
    python -u -m src.gepa_two_step \
        --backend omni \
        --descriptions "$base"/describe_video/describe_*_dev319.jsonl \
        --train-ids "$shared/dev319_feedback_ids.txt" \
        --val-ids "$shared/dev319_pareto_ids.txt" \
        --reflection-lm ollama_chat/gemma4:31b \
        --minibatch-schedule "$shared/minibatch_schedule.json" \
        --mutable-prompt "$shared/douyin_label_v0.yaml" \
        --seed 42 \
        --run-dir "$out" \
        --out-yaml "$base/douyin_label_v1_dev319.yaml" \
        2>&1 | tee "$out.log"
done
