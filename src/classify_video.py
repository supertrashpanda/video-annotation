"""Single-step pipeline: classify each video directly with Gemini and a codebook.

Reads cached videos from data/videos/ (run src.download_videos first), sends each
video together with the codebook prompt to Gemini, and writes one JSON record per
video to outputs/classify_video/<codebook>_<model>_<run_id>.jsonl.

The run_id is a hash of everything that affects the output (model, prompt, codebook,
temperature, thinking, ...). Re-running with identical settings resumes the same
file and skips finished videos; changing any setting starts a new run file.

Usage (from the repository root):
    export GEMINI_API_KEY="..."
    python -m src.classify_video --dry-run            # show the prompt and run_id only
    python -m src.classify_video --limit 10           # small test
    python -m src.classify_video                      # all cached videos
    python -m src.classify_video --ids dev_ids.txt    # a fixed subset
"""
from __future__ import annotations

import argparse
import json

import yaml
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.codebook import MUTABLE_KEYS, Codebook, load_codebook, load_mutable
from src.common import (append_jsonl, load_config, load_dataset, log_failure, now_iso,
                        read_jsonl, resolve, select_rows, short_hash, video_path)

TASK = "classify_video"
USER_MESSAGE = "Watch this video and classify it according to the codebook."
# With include_desc, the post title (the `desc` column) is sent before the instruction.
TITLE_TEMPLATE = "Title posted with the video: {desc}\n\n"


def user_message(desc: str | None, include_desc: bool) -> str:
    if not include_desc:
        return USER_MESSAGE
    desc = " ".join(str(desc or "").split()) or "(no title)"
    return TITLE_TEMPLATE.replace("{desc}", desc) + USER_MESSAGE


# How the input is described in the prompt; everything else in the prompt is shared.
#   "video"             single-step, video only (ablation)
#   "video+title"       single-step, video and its post title (default)
#   "description+title" two-step, step 2: text description of the video and its title
INPUT_MODES = ("video", "video+title", "description+title")
VIDEO_INTRO = ("You will watch one short video, including its visuals, audio, speech, music, "
               "and on-screen text")


def input_wording(mode: str) -> dict:
    """Template wording that depends on what the model receives as input."""
    if mode == "video+title":
        return {"{input_intro}": VIDEO_INTRO + ", and read the title the account posted with it",
                "{evidence}": "the video (visuals, audio, speech, and on-screen text) together with "
                              "its title"}
    if mode == "video":
        return {"{input_intro}": VIDEO_INTRO,
                "{evidence}": "what is shown and said in the video itself: visuals, audio, speech, "
                              "and on-screen text"}
    if mode == "description+title":
        return {"{input_intro}": ("You will read a text description of one short video, written by "
                                  "another model that watched the video (marks such as [inaudible], "
                                  "[illegible], or [unclear] mean that content could not be made "
                                  "out), together with the title the account posted with it"),
                "{evidence}": "the description of the video (speech, on-screen text, people, "
                              "visuals, sound, and sequence) together with its title"}
    raise ValueError(f"unknown input mode {mode!r}; expected one of {INPUT_MODES}")


def input_mode(include_desc: bool) -> str:
    return "video+title" if include_desc else "video"


# ───────────────────────── prompt ─────────────────────────
def output_instructions(include_reasoning: bool, include_subcategory: bool) -> str:
    fields = (["reasoning"] if include_reasoning else []) + \
             (["subcategory"] if include_subcategory else []) + ["label"]
    lines = ["- Respond in JSON with these fields, in this order: "
             + ", ".join(f"`{f}`" for f in fields) + "."]
    if include_reasoning:
        what = ("which subcategory definition the video fits and why" if include_subcategory
                else "which codebook criteria the video meets")
        lines.append(f"  - `reasoning`: a brief explanation (2-4 sentences) of {what}.")
    if include_subcategory:
        lines.append("  - `subcategory`: the one subcategory whose definition the video fits best, "
                     "spelled exactly as in the codebook.")
        lines.append("  - `label`: the category that this subcategory belongs to.")
    else:
        lines.append("  - `label`: the category.")
    return "\n".join(lines)


def build_system_prompt(template: str, codebook: Codebook, mutable: dict, include_reasoning: bool,
                        include_subcategory: bool, include_desc: bool = True,
                        few_shot_block: str = "", mode: str | None = None) -> str:
    """Fixed parts (template, codebook, output format) + mutable components
    (examples, clarifications). str.replace rather than str.format so braces inside the
    inserted text are safe."""
    for key in MUTABLE_KEYS:
        if f"{{{key}}}" not in template:
            raise ValueError(f"Prompt template has no {{{key}}} placeholder.")
    out = template.replace("{codebook}", codebook.render())
    for placeholder, text in input_wording(mode or input_mode(include_desc)).items():
        out = out.replace(placeholder, text)
    for key in MUTABLE_KEYS:
        out = out.replace(f"{{{key}}}", (mutable.get(key) or "").strip() or "(none)")
    return (out
            .replace("{label_list}", ", ".join(f'"{n}"' for n in codebook.label_names))
            .replace("{output_instructions}", output_instructions(include_reasoning, include_subcategory))
            .replace("{few_shot_block}", few_shot_block)  # few-shot: not implemented yet
            .strip())


REASONING_MAX_CHARS = 1000   # local constrained decoding only; the prompt asks for 2-4 sentences


def json_schema(codebook: Codebook, include_reasoning: bool, include_subcategory: bool) -> dict:
    """The output schema as plain JSON Schema, for local models with constrained decoding
    (src.constrained). Same fields, values and order as response_schema below:
    reasoning -> subcategory -> label; label and subcategory limited to the codebook.
    `reasoning` is capped at REASONING_MAX_CHARS so a model that keeps writing cannot use
    up max_new_tokens before the label: the string is closed at the cap and the JSON is
    completed."""
    props = {"label": {"type": "string", "enum": list(codebook.label_names)}}
    order = ["label"]
    if include_subcategory:
        props["subcategory"] = {"type": "string", "enum": list(codebook.subcategory_names)}
        order = ["subcategory"] + order
    if include_reasoning:
        props["reasoning"] = {"type": "string", "maxLength": REASONING_MAX_CHARS}
        order = ["reasoning"] + order
    return {"type": "object", "properties": {k: props[k] for k in order}, "required": order,
            "additionalProperties": False}


def response_schema(codebook: Codebook, include_reasoning: bool,
                    include_subcategory: bool):
    from google.genai import types
    props = {"label": types.Schema(type=types.Type.STRING, enum=codebook.label_names)}
    order = ["label"]
    if include_subcategory:
        props["subcategory"] = types.Schema(type=types.Type.STRING, enum=codebook.subcategory_names)
        order = ["subcategory"] + order
    if include_reasoning:
        props["reasoning"] = types.Schema(type=types.Type.STRING)
        order = ["reasoning"] + order  # generated in this order: reasoning -> subcategory -> label
    return types.Schema(type=types.Type.OBJECT, properties=props, required=order,
                        property_ordering=order)


def parse_response(resp, codebook: Codebook, include_reasoning: bool,
                   include_subcategory: bool) -> dict:
    text = resp.text
    if not text:
        from src import gemini_utils as gu
        raise RuntimeError(f"empty response (finish_reason={gu.finish_reason(resp)})")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise RuntimeError(f"response is not valid JSON: {text[:200]!r}")
    label = str(data.get("label", "")).strip()
    if label not in codebook.label_names:
        raise RuntimeError(f"label {label!r} is not in the codebook")
    out = {"label": label, "reasoning": data.get("reasoning") if include_reasoning else None,
           "subcategory": None, "subcategory_consistent": None}
    if include_subcategory:
        sub = str(data.get("subcategory", "")).strip()
        if sub not in codebook.parent_of:
            raise RuntimeError(f"subcategory {sub!r} is not in the codebook")
        # An inconsistent pair is recorded, not treated as a failure.
        out.update(subcategory=sub, subcategory_consistent=codebook.parent_of[sub] == label)
    return out


# ───────────────────────── main ─────────────────────────
def classify_one(row, cfg, client, model, gen_config, codebook, include_reasoning,
                 include_subcategory, include_desc, run_info, out_path, failed_log) -> bool:
    from src import gemini_utils as gu
    vid = row["vid"]
    path = video_path(cfg, vid)
    gcfg = cfg["gemini"]
    try:
        with gu.video_part(client, path, gcfg.get("inline_limit_mb", 18)) as vpart:
            msg = user_message(row.get(cfg["data"].get("desc_col", "desc")), include_desc)
            resp = gu.generate(client, model, [vpart, msg], gen_config,
                               gcfg.get("max_retries", 5))
        pred = parse_response(resp, codebook, include_reasoning, include_subcategory)
    except Exception as e:
        print(f"FAIL {vid}: {str(e)[:200]}")
        log_failure(failed_log, vid, TASK, e)
        return False

    label_col = cfg["data"]["label_col"]
    record = {
        "vid": vid,
        "video_id": row.get("video_id"),
        "pred_label": pred["label"],
        "pred_subcategory": pred["subcategory"],
        "subcategory_consistent": pred["subcategory_consistent"],
        "reasoning": pred["reasoning"],
        "human_label": row.get(label_col),
        **{c: row.get(c) for c in cfg["data"].get("extra_cols", []) if c != label_col},
        "video_size_mb": round(path.stat().st_size / 1024 / 1024, 2),
        "finish_reason": gu.finish_reason(resp),
        "model_version": getattr(resp, "model_version", None),  # what the API actually served
        **gu.usage(resp),
        **run_info,
        "generated_at": now_iso(),
    }
    append_jsonl(out_path, record)
    mark = "✓" if pred["label"] == record["human_label"] else "·"
    sub = f" [{pred['subcategory']}{'' if pred['subcategory_consistent'] in (True, None) else ' - INCONSISTENT'}]" \
        if pred["subcategory"] else ""
    print(f"{mark} {vid}: {pred['label']}{sub}  (human: {record['human_label']})")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--ids", help="text file with one vid per line")
    ap.add_argument("--limit", type=int, help="only the first N rows (after --ids)")
    ap.add_argument("--dry-run", action="store_true", help="print prompt and run info, make no API calls")
    args = ap.parse_args()

    from src import gemini_utils as gu
    cfg = load_config(args.config)
    tcfg, gcfg = cfg[TASK], cfg["gemini"]
    model = gcfg["model"]
    include_reasoning = bool(tcfg.get("include_reasoning", True))

    codebook = load_codebook(tcfg["codebook"])
    labels = codebook.label_names
    include_subcategory = bool(tcfg.get("include_subcategory", True))
    include_desc = bool(tcfg.get("include_desc", True))
    if include_subcategory and not codebook.has_subcategories:
        print("Note: codebook has no subcategories; `include_subcategory` is ignored.")
        include_subcategory = False
    if codebook.empty_definitions():
        print(f"Warning: codebook has no definitions for {codebook.empty_definitions()}; "
              f"the model will only see the category names.")

    template = resolve(tcfg["prompt_template"]).read_text(encoding="utf-8")
    mutable_path = tcfg.get("mutable_prompt")
    mutable = load_mutable(mutable_path, codebook) if mutable_path else {}
    system_prompt = build_system_prompt(template, codebook, mutable, include_reasoning,
                                        include_subcategory, include_desc)
    # The user message differs per video only by the title; hash its template.
    user_template = (TITLE_TEMPLATE if include_desc else "") + USER_MESSAGE

    # Everything that affects model output goes into the run signature.
    settings = {
        "task": TASK,
        "model": model,
        "temperature": gcfg.get("temperature", 0.0),
        "seed": gcfg.get("seed"),
        "thinking": gu.thinking_settings(gcfg),
        "media_resolution": gcfg.get("media_resolution"),
        "include_reasoning": include_reasoning,
        "include_subcategory": include_subcategory,
        "shots": 0,
        "prompt_hash": short_hash(system_prompt + "\n\n" + user_template),
        "codebook": codebook.name,
        "codebook_hash": codebook.hash,
        "mutable_prompt": str(mutable_path) if mutable_path else None,
        "mutable_hash": short_hash(mutable) if mutable else None,
    }
    if include_desc:   # added only when on, so earlier runs without the title keep their run_id
        settings["include_desc"] = True
    run_id = short_hash(settings)
    run_info = {"run_id": run_id, **{k: v for k, v in settings.items() if k != "task"}}

    out_dir = resolve(tcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{codebook.name}_{model}_{run_id}"
    out_path = out_dir / f"{stem}.jsonl"
    failed_log = out_dir / f"{stem}_failed.log"

    # Select rows, keep those with a cached video, skip those already done in this run.
    df = load_dataset(cfg)
    unknown = sorted(set(df[cfg["data"]["label_col"]]) - set(labels))
    if unknown:
        print(f"Warning: human labels not in the codebook: {unknown}")
    df = select_rows(df, args.ids, args.limit)
    cached = df[df["vid"].map(lambda v: video_path(cfg, v).exists())]
    done = {r["vid"] for r in read_jsonl(out_path) if r.get("pred_label")}
    todo = cached[~cached["vid"].isin(done)]

    print(f"Run {run_id}  ->  {out_path.relative_to(resolve('.'))}")
    print(f"{len(df)} selected | {len(df) - len(cached)} not cached (run src.download_videos) | "
          f"{len(done & set(cached['vid']))} already done | {len(todo)} to classify\n")

    if args.dry_run:
        print("=" * 30 + " SYSTEM PROMPT " + "=" * 30)
        print(system_prompt)
        print("=" * 30 + " USER MESSAGE " + "=" * 31)
        example = next((d.iloc[0] for d in (todo, cached, df) if len(d)), None)
        desc = None if example is None else example.get(cfg["data"].get("desc_col", "desc"))
        print("[video]\n" + user_message(desc, include_desc))
        print("=" * 75)
        print(json.dumps(settings, indent=2, ensure_ascii=False))
        return

    # Save run metadata (full prompt + settings) once per run for reproducibility.
    meta_path = out_dir / f"{stem}.meta.json"
    if not meta_path.exists():
        meta_path.write_text(json.dumps({**settings, "run_id": run_id, "created_at": now_iso(),
                                         "system_prompt": system_prompt, "user_message": user_template,
                                         "codebook_path": str(codebook.path)},
                                        indent=2, ensure_ascii=False), encoding="utf-8")

    client = gu.make_client()
    gen_config = gu.build_generation_config(gcfg, system_prompt, response_schema(codebook, include_reasoning, include_subcategory))

    ok = 0
    rows = todo.to_dict("records")
    with ThreadPoolExecutor(max_workers=tcfg.get("workers", 4)) as pool:
        futs = [pool.submit(classify_one, r, cfg, client, model, gen_config, codebook,
                            include_reasoning, include_subcategory, include_desc, run_info, out_path,
                            failed_log) for r in rows]
        for i, f in enumerate(as_completed(futs), 1):
            ok += bool(f.result())
            if i % 50 == 0:
                print(f"── progress {i}/{len(rows)}, {ok} ok")

    print(f"\nDone: {ok} classified, {len(rows) - ok} failed. Results: {out_path}")
    if len(rows) - ok:
        print(f"Failures logged to {failed_log}. Re-run the same command to retry them.")

    # Quick accuracy summary over the whole run file (full evaluation comes later).
    recs = read_jsonl(out_path)
    if recs:
        acc = sum(r["pred_label"] == r["human_label"] for r in recs) / len(recs)
        print(f"Raw agreement with human labels so far: {acc:.1%} (n={len(recs)})")


if __name__ == "__main__":
    main()
