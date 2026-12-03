# video-annotation

Single-step vs. two-step (describe-then-classify) MLLM pipelines for codebook-based
video classification. Currently implemented: video caching and the **single-step
pipeline** (`classify_video`) with Gemini, zero-shot.

## Setup (macOS)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY="..."          # never commit the key
```

Put the dataset at `data/raw.csv` (needs a `video_url` column; the human label column is
set in `config.yaml`). Read IDs as strings: 19-digit Douyin IDs are corrupted by any tool
that parses them as numbers (Excel, `read.csv` without `colClasses`).

## Workflow

All commands are run from the repository root.

```bash
# 1. Sample (cap per label) and split into train/dev/test -> data/splits/
python -m src.make_splits --dry-run      # preview sizes
python -m src.make_splits

# 2. Download only the sampled videos (re-run to retry failures; some will be gone)
python -m src.download_videos --ids data/splits/all_ids.txt
python -m src.make_splits --report       # usable videos per split / label (attrition)

# 3. Inspect the rendered prompt and run settings without calling the API
python -m src.classify_video --dry-run

# 4. Classify
python -m src.classify_video --limit 20
python -m src.classify_video --ids data/splits/dev_ids.txt
```

## Layout

```
config.yaml                 model, decoding, thinking, paths, concurrency
codebooks/douyin_label.yaml codebook (Halterman & Keith 2026 structure) - TODO: definitions
prompts/classify_video.md   task instructions; {codebook} etc. are filled in by code
src/
  common.py                 config, dataset loading (vid key), JSONL helpers
  codebook.py               load + render codebook (shared with the future text classifier)
  gemini_utils.py           generation config, video input, retries, token usage
  download_videos.py        local video cache: data/videos/{vid}.mp4
  make_splits.py            label-capped sampling + stratified train/dev/test split
  classify_video.py         single-step pipeline
outputs/classify_video/     <codebook>_<model>_<run_id>.jsonl (+ .meta.json, _failed.log)
```

## Runs and reproducibility

`run_id` is a hash of everything that affects model output: model, temperature, seed,
thinking settings, media resolution, reasoning on/off, the full rendered prompt, and the
codebook file. Re-running with identical settings resumes the same output file and only
processes unfinished videos. Changing any of them (e.g. editing the codebook during
development) automatically starts a new run file, so earlier results are never mixed in.
Each run also saves `<stem>.meta.json` with the exact prompt and settings.

Each output record contains the prediction, optional reasoning, the human label (and
`category`, `desc`), token counts (prompt / output / thinking) for cost reporting, the
finish reason, and the run settings.

## Not yet implemented

few-shot prompting, `describe_video`, `classify_text`,
open-weight models (Qwen-Omni, Qwen/Gemma text models), evaluation, ASR+OCR baseline.
