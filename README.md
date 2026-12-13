# video-annotation

Single-step vs. two-step (describe-then-classify) MLLM pipelines for codebook-based
video classification. Currently implemented: video caching, the **single-step
pipeline** (`classify_video`) and the **two-step pipeline** (`describe_video` ->
`classify_text`), both with Gemini, zero-shot.

## Setup (macOS)

Requires **Python 3.11 or later**. The thinking setting (`thinking_level`) needs
google-genai >= 1.51, which does not install on Python 3.9.

```bash
conda create -n va python=3.11 -y && conda activate va   # or: python3.11 -m venv .venv
pip install -r requirements.txt
export GEMINI_API_KEY="..."          # never commit the key
```

## Data

`data/raw.csv` holds 4,966 human-coded Douyin videos from government-affiliated accounts,
from the coding in Lu et al. (2025). Columns:

| column | content |
|---|---|
| `video_id` | 19-digit Douyin video ID (read as text) |
| `desc` | video caption / title |
| `category` | original subcategory from the human coding |
| `video_url` | play URL; the `video_id=` parameter in it (`vid`) is the key used by all scripts |
| `source_file` | source file the row came from |
| `label` | one of 4 categories, mapped from `category` following Appendix D |

| label | subcategories (`category`) | n |
|---|---|---|
| party-line propaganda | Party-line ideology, National leaders, Performance legitimacy, Government routines | 1,111 |
| moral society | Morality of officials, Morality of ordinary people, Punishment for immorality | 3,069 |
| entertainment | Entertainment, Local advertising, Negative sensational | 696 |
| government announcements | Announcements/policies/guidance on life | 90 |

Government routines is mapped to party-line because Appendix D lists government meetings
and routine activities under performance legitimacy. Videos coded as Nationalism or Other
are not included.

Read IDs as strings: 19-digit Douyin IDs are corrupted by any tool that parses them as
numbers (Excel; R `read.csv`/`read_csv` without specifying the column type).

## Workflow

All commands are run from the repository root.

```bash
# 1. Splits are fixed and versioned in data/splits/ (see "Splits") - do not regenerate.
#    Only if data/raw.csv changes: python -m src.make_splits --overwrite

# 2. Download only the sampled videos (re-run to retry failures; some will be gone)
python -m src.download_videos --ids data/splits/all_ids.txt
#    Deleted videos can come back as a valid mp4 showing "video not available".
#    Files matching download.placeholder_md5 (config.yaml) are moved to
#    data/videos/_unavailable/ and skipped; to clean a cache made before this check:
python -m src.download_videos --check-cache
python -m src.make_splits --report       # usable videos per split / label (attrition)

# 3. Inspect the rendered prompt and run settings without calling the API
python -m src.classify_video --dry-run

# 4. Classify
python -m src.classify_video --limit 20
python -m src.classify_video --ids data/splits/dev_ids.txt

# 5. Evaluate a run against the human labels (run file path or just its run_id)
python -m src.evaluate <run_id> --ids data/splits/dev_ids.txt
```

`src.evaluate` reports accuracy, per-label precision / recall / F1, macro-F1,
Krippendorff's alpha (nominal; model and human label treated as two coders), the
confusion matrix, subcategory–label consistency and token usage. Macro-F1 averages over
the labels that have human examples among the evaluated videos; labels without any are
listed and left out. Videos in `data/videos/_unavailable/` are excluded. Results are
written to `outputs/evaluate/` (`_metrics.json`, `_confusion.csv`, `_errors.csv`; the
errors file lists each misclassified video with its title, original subcategory and the
model's reasoning).

### Two-step pipeline

```bash
# Step 1: video -> text description (video only; the title is not sent)
python -m src.describe_video --ids data/splits/dev_ids.txt
# Step 2: title + description -> category (pass the step-1 run_id it printed)
python -m src.classify_text --descriptions <describe run_id> --ids data/splits/dev_ids.txt
python -m src.evaluate <classify_text run_id> --ids data/splits/dev_ids.txt
```

Step 1 (`prompts/describe_video.md`) returns free text under the headings SPEECH,
ON-SCREEN TEXT, PEOPLE, VISUALS, SOUND, SEQUENCE; a record missing any heading is kept
and listed in `missing_headings`. Step 2 classifies exactly as the single-step pipeline
does: the same template (`prompts/classify_video.md`), codebook, examples,
clarifications, output (`reasoning` -> `subcategory` -> `label`, one category), JSON
schema and checks, all taken from the `classify_video` config section. Only the input
differs: the step-1 description and the title instead of the video and the title. The
template's input sentences are filled by input mode (`video+title`, `video`,
`description+title`; see `input_wording()` in `src/classify_video.py`). The step-2
run_id includes the step-1 run_id, so each result is tied to its descriptions.
Outputs: `outputs/describe_video/`, `outputs/classify_text/`.

**Repetition rule.** Small local models sometimes loop while writing a description (the
same caption or list written again and again until the token limit). Before step 2
reads a description, `src.loops` applies one fixed rule: a block of 8-600 characters
repeated five or more times in a row is kept once, and an incomplete copy at the very
end of a cut-off description is dropped. The rule uses only the text (not labels,
predictions, or the finish reason), is applied to every description, and never changes
the step-1 file. It is part of the step-2 run signature (`loop_rule`); `--keep-loops`
uses the descriptions as written. Step-2 records carry `description_degenerate`,
`description_loop_start`, `description_chars_removed` and `description_finish_reason`,
so the share of descriptions the rule changed can be reported. The rule does not restore
headings that a looping description never reached (see `missing_headings`).

### Models (backends)

Each task script takes `--backend` (default: the `backend` key of its config section):

| backend   | model                                  | classify_video | describe_video | classify_text |
|-----------|----------------------------------------|:--:|:--:|:--:|
| `gemini`  | Gemini API (`gemini:` in config)        | ✓ | ✓ | ✓ |
| `omni`    | Qwen2.5-Omni, local GPU (`omni:`)       | ✓ video + audio | ✓ video + audio | ✓ text only |
| `text_lm` | local text-only model, e.g. Qwen3-8B (`text_lm:`) | | | ✓ |

The prompt, codebook, output schema and checks do not depend on the backend. Every
backend's output is constrained to the same JSON schema (keys in the order reasoning ->
subcategory -> label; label and subcategory limited to the codebook): Gemini enforces it
through the API's structured output, local models through constrained decoding
(`constrained_decoding: true`, lm-format-enforcer; `src/constrained.py`, `reasoning` at
most 1000 characters). Every complete reply therefore names exactly one category; a reply
cut off by `max_new_tokens` (local models; set per task in the config) is logged as a
failure. `--model-path` overrides a local model folder. Local models run one video at a
time; `scripts/run_omni.sh` runs single step and both two-step steps with Qwen2.5-Omni on
a GPU machine without Slurm (e.g. Jetstream), `slurm/` has ROAR job scripts.

```bash
python -m src.classify_video --backend omni --ids data/splits/pilot20_ids.txt --limit 3
python -m src.describe_video --backend omni --ids data/splits/pilot20_ids.txt --limit 3
python -m src.classify_text  --backend omni --descriptions <omni describe run_id>
python -m src.classify_text  --backend text_lm --model-path /path/to/Qwen3-8B --descriptions <run_id>
IDS=data/splits/pilot20_ids.txt LIMIT=3 bash scripts/run_omni.sh      # all three, Omni
```

Local models need (in their own environment): torch, transformers (>= 4.52 for
Qwen2.5-Omni), accelerate, lm-format-enforcer, and for video qwen-omni-utils with a video
reader (decord or a torchvision that has `io.read_video`). qwen-omni-utils reads the
audio track through librosa's audioread fallback, which librosa 1.0 removed
("Invalid file: <audioread...>"), so use `librosa<1.0`.

## Qwen2.5-Omni two-step: design principles

The two-step pipeline with Qwen2.5-Omni-7B (`--backend omni` for both steps) is the
baseline that prompt optimization starts from. The principles below describe how it is
built and why; they are design decisions, not results.

**What is compared.** Single-step and two-step share the classifier: the same template,
codebook, examples, clarifications, JSON schema and constrained decoding. The only
difference is what the classifier reads - the video and the title (single step), or a
text description of the video and the title (two-step). The title is an input in both.
The subcategory is the model's stated rationale and is not scored.

**Step 1 (video -> description).**
- *Observable content only.* The prompt asks for what can be seen or heard and forbids
  interpreting the video's purpose, message or genre. It does not mention the codebook or
  its category names, so the description is category-agnostic and step 1 can be
  developed and optimized separately from the classifier.
- *Fixed headings.* SPEECH, ON-SCREEN TEXT, PEOPLE, VISUALS, SOUND, SEQUENCE, always all
  six; "None." for an empty one. Speech and on-screen text are transcribed in the
  original language. This makes descriptions comparable across videos and lets missing
  sections be detected (`missing_headings`).
- *No timestamps.* The model sees at most 32 frames sampled evenly over the video
  (`max_frames`), so fine-grained times are not observable and the model has to invent
  them. Order is expressed in words ("at the start", "later").
- *Each item written once, sections bounded.* A 7B model decoding greedily can fall into
  repetition loops. In pilot runs, prompts that asked for exhaustive coverage, a
  timestamp per item or unbounded numbering of people coincided with loops. The prompt
  therefore asks for each recurring element (caption, logo, alternating views) to be
  mentioned once, caps the number of people (P1-P5 plus one "Others" line), the scene
  lines and the sequence summary, and tells the model that a short section is fine and
  to move on when it has covered what is there. Prohibitions alone were not reliably
  followed by the model, so the prompt removes the triggers rather than relying on
  "do not repeat".
- *Output cap.* `describe_video.max_new_tokens` limits length; a description that hits it
  is kept and flagged `finish_reason: LENGTH`.

**Handling degenerate descriptions.** Failures are recorded, not hidden, and are handled
by one deterministic rule that does not look at labels or predictions (see "Repetition
rule" above). The step-1 file is never modified; step 2 reads a cleaned copy, and
`--keep-loops` runs step 2 on the descriptions as written, so the effect of the rule can
be measured. The rule's threshold is fixed before development-set runs and is not tuned
on individual videos. Report the share of descriptions that were truncated, missing
headings, or changed by the rule next to every two-step result.

**Step 2 (description + title -> label).** Text-only, constrained to the same JSON
schema as the single step (`reasoning` -> `subcategory` -> `label`). It has no access to
the video, so anything the description leaves out cannot be recovered; this information
loss, and errors that step 1 passes on, are the main costs of the two-step design. The
step-1 run_id is part of the step-2 run_id, so every result is tied to its descriptions.

**Decoding.** Greedy (`do_sample: false`), so a re-run reproduces the same output and
failures cannot be fixed by simply retrying. Any retry mechanism would have to change
the decoding settings and be applied by a criterion that does not use labels.

**Evaluation protocol.**
- Metrics: macro-F1 (the main one, because government announcements is rare),
  per-label F1, accuracy and Krippendorff's alpha (see `src.evaluate`).
- The pilot set (`pilot20_ids.txt`) is for checking that the pipeline works; it has too
  few videos, and over-represents government announcements, to choose between designs.
- Development-set results are diagnostic. The pre-optimization baseline is run on dev
  and kept as its own run_ids; conditions (single step, two-step, with or without the
  repetition rule) are reported separately, never merged.
- The test set is run once, at the end, for the baseline and the final optimized
  candidate together.

**Optimization scope.** Prompt optimization (GEPA) edits only mutable text; the codebook,
output schema, decoding and checks stay fixed.
- Step 2: the candidate is `{"examples": ..., "clarifications": ...}`. Example titles
  must come from the train split only, since any dev or test title in the prompt would
  leak.
- Step 1 (if optimized): changes to the description prompt must keep the constraints
  above (no timestamps, bounded sections, no category names), and are judged on the
  loop / truncation rate as well as on classification metrics. Because a candidate
  changes the descriptions, step-1 outputs are cached by describe-prompt hash and reused
  when only step 2 changes.
- Optimization uses a dev subset; a separate dev subset and then test are used to report
  the improvement.

## Splits

`data/splits/` is generated once by `src/make_splits.py` (settings in the `splits`
section of `config.yaml`, seed 20261202) and committed, so every experiment uses the
same sets:

- Each label is capped at 500 videos, down-sampled proportionally to its subcategories.
- Within each label, videos are split train : dev : test = 25 : 75 : 200, stratified by
  subcategory. Labels with fewer than 200 videos keep only 5 in train; the rest is split
  dev : test.
- Videos used as examples in the codebook (`splits.force_train`) are always in train.

| label | train | dev | test |
|---|---|---|---|
| party-line propaganda | 42 | 125 | 333 |
| moral society | 42 | 125 | 333 |
| entertainment | 42 | 125 | 333 |
| government announcements | 5 | 23 | 62 |
| total | 131 | 398 | 1,061 |

**train** only supplies codebook / few-shot examples. **dev** is for developing the
codebook, prompts, and other design choices. **test** is held out until the final
evaluation and is run once.

Counts above are before download attrition; `python -m src.make_splits --report` shows how
many videos per split and label are actually available, and how many were removed (the
server returned its placeholder file instead of the video).

### Video availability (downloaded December 2026)

Of the 1,590 sampled videos, **1,304 (82.0%) are usable**. The other 286 could not be
obtained: 226 downloads failed (e.g. dead links), and for 60 the server returned a
"video not available" placeholder instead of the video (moved to `data/videos/_unavailable/`).

| label | sampled | usable | placeholder | usable % |
|---|---|---|---|---|
| moral society | 500 | 429 | 14 | 85.8 |
| party-line propaganda | 500 | 412 | 20 | 82.4 |
| entertainment | 500 | 399 | 22 | 79.8 |
| government announcements | 90 | 64 | 4 | 71.1 |

| split | sampled | usable | placeholder |
|---|---|---|---|
| train | 131 | 107 | 5 |
| dev | 398 | 319 | 19 |
| test | 1,061 | 878 | 36 |

Usable videos in government announcements: train 4, dev 18, test 42.

Attrition differs by label (4 labels x usable / not usable: chi-squared = 13.82, df = 3,
p = 0.003). Government announcements loses more videos than the other labels (all splits,
Fisher's exact test p = 0.010; test split p = 0.003), so results for this label may
reflect a selected subset of the original sample. Placeholder files are spread evenly
across labels (chi-squared = 2.03, p = 0.57); the difference comes from failed downloads.
Unusable videos stay in the split files and are skipped by all scripts.
Per-split, per-label counts: `data/splits/availability.csv`.

## Prompt design

The system prompt is assembled from a template with placeholders
(`prompts/classify_video.md`); `build_system_prompt()` in `src/classify_video.py` fills
them in. Each video is then sent as the user message, followed by its post title and
one short instruction:

```
[video]
Title posted with the video: <desc>

Watch this video and classify it according to the codebook.
```

The post title (`desc`) is part of the input in every condition (`include_desc: true`);
the system prompt says the decision is based on the video together with its title.
Setting `include_desc: false` removes the title line and restores the video-only wording;
it is meant only for an ablation. Runs without the title (e.g. the first pilot,
run_id `f8083d9f`) keep their original run_id.

```
role and task                        fixed     template
## Codebook        {codebook}        fixed     codebooks/douyin_label.yaml (rendered)
## Examples        {examples}        mutable   prompts/mutable/douyin_label_v0.yaml
## Clarifications  {clarifications}  mutable   prompts/mutable/douyin_label_v0.yaml
## Instructions    {label_list},     fixed     category names from the codebook;
                    {output_instructions}      output format from the config switches
```

- **Fixed part** - the codebook: definitions of the 4 categories and their 13
  subcategories, adapted from Appendix D. It operationalizes the categories and is never
  changed by prompt optimization. The prompt states that a video belongs to a category if
  it fits any one of that category's subcategories.
- **Mutable part** - two components that may be revised by hand or by GEPA:
  `examples` (example video titles, each tagged with its subcategory) and
  `clarifications` (boundary rules between categories; written for this project, not
  from Appendix D). For GEPA, these two texts are the whole candidate
  (`{"examples": ..., "clarifications": ...}`); the fixed parts are added by our code
  when a candidate is evaluated, so the optimizer cannot edit them.
- The output is also constrained by a JSON schema passed to the API (allowed labels and
  subcategories, field order), which is fixed.
- The full text of every file involved enters the run_id, and each run saves the
  assembled prompt in `<stem>.meta.json`. `python -m src.classify_video --dry-run` prints
  the assembled prompt.

Subcategory names match the `category` column, except that government announcements is
split into Announcements, Policies, and Guidance on life (the three types of content
Appendix D describes for this category).

## Model output

The classification target is the 4-category `label`. With `include_subcategory: true`
(config), the model answers in this order: `reasoning` -> `subcategory` (the
subcategory it relies on, one of 13) -> `label`. The subcategory is a structured
justification: it is recorded, and checked for consistency with the label (an
inconsistent pair is flagged, not treated as a failure), but it is **not** compared with
the human subcategory in evaluation.

## Layout

```
config.yaml                 model, decoding, thinking, paths, concurrency
codebooks/douyin_label.yaml codebook v2.0 (fixed): category + subcategory definitions,
                            adapted from Lu et al. (2025) Appendix D
prompts/mutable/            mutable prompt components: examples, clarifications
prompts/classify_video.md   classification template (single step and two-step step 2);
                            {codebook}, {examples}, {clarifications}, {input_intro} etc.
                            are filled in by code
prompts/describe_video.md   two-step pipeline, step 1: video -> text description
                            (headings SPEECH / ON-SCREEN TEXT / PEOPLE / VISUALS / SOUND / SEQUENCE)
data/
  raw.csv                   human-coded dataset (see "Data")
  splits/                   fixed train/dev/test ids, splits.csv, split_summary.csv
  videos/                   local video cache (not in git)
src/
  common.py                 config, dataset loading (vid key), JSONL helpers
  codebook.py               load + render codebook (shared with the future text classifier)
  download_videos.py        local video cache: data/videos/{vid}.mp4
  make_splits.py            label-capped sampling + stratified train/dev/test split
  classify_video.py         single step: video + title -> label (prompt, schema, checks)
  describe_video.py         two-step, step 1: video -> description
  classify_text.py          two-step, step 2: description + title -> label
  backends/                 one module per model backend, same generate() interface:
    gemini.py               Gemini API: generation config, video input, retries, usage
    omni.py                 Qwen2.5-Omni (video + audio, or text only), local GPU
    text_lm.py              local text-only model (e.g. Qwen3-8B), CPU or GPU
  constrained.py            constrained decoding for local models (lm-format-enforcer)
  evaluate.py               metrics for one run against the human labels
scripts/run_omni.sh         Qwen2.5-Omni: single step + two-step, no Slurm (Jetstream)
slurm/                      ROAR job scripts
outputs/classify_video/     <codebook>_<model>_<run_id>.jsonl (+ .meta.json, _failed.log)
outputs/describe_video/     describe_<model>_<run_id>.jsonl
outputs/classify_text/      <codebook>_<model>_<run_id>.jsonl (run_id includes the description run)
outputs/evaluate/           <run>[__<ids>]_metrics.json, _confusion.csv, _errors.csv
```

## Runs and reproducibility

`run_id` is a hash of everything that affects model output: model and decoding settings
(for Gemini temperature, seed, thinking, media resolution; for local models frames,
audio, output cap, constrained decoding), reasoning and subcategory on/off, the full
rendered prompt, and the codebook file. Re-running with identical settings resumes the same output file and only
processes unfinished videos. Changing any of them (e.g. editing the codebook during
development) automatically starts a new run file, so earlier results are never mixed in.
Each run also saves `<stem>.meta.json` with the exact prompt and settings.

Each output record contains the predicted label, the predicted subcategory and whether
it is consistent with the label (`pred_subcategory`, `subcategory_consistent`), optional
reasoning, the human label (and `category`, `desc`), token counts (prompt / output / thinking) for cost reporting, the
finish reason, the model version reported by the API (`model_version`; a model alias can
point to a newer version), and the run settings.

## Not yet implemented

few-shot prompting, other open-weight models (e.g. Gemma 4; a new backend module),
confidence intervals in evaluation, ASR+OCR baseline.
