"""Two-step pipeline, step 1: describe each video in text with a multimodal model.

Sends each cached video with the description prompt (prompts/describe_video.md) and
writes one record per video, holding the free-text description, to
outputs/describe_video/describe_<model>_<run_id>.jsonl. Step 2 (src.classify_text)
reads this file.

Only the video is sent: the post title is not part of step 1, so the description
reports what is seen and heard. Step 2 receives the title together with the
description.

The run_id is a hash of everything that affects the output (model, prompt,
temperature, thinking, ...). Re-running with identical settings resumes the same
file and skips finished videos.

Backends (src.backends): gemini (default) or omni (Qwen2.5-Omni, local GPU, with the
audio track when use_audio_in_video is on). The description is free text (no schema).

Usage (from the repository root):
    export GEMINI_API_KEY="..."
    python -m src.describe_video --dry-run
    python -m src.describe_video --ids data/splits/pilot20_ids.txt
    python -m src.describe_video --backend omni --ids data/splits/pilot20_ids.txt --limit 3
"""
from __future__ import annotations

import argparse
import json
import re

from src.common import (append_jsonl, load_config, load_dataset, log_failure, now_iso,
                        read_jsonl, resolve, run_rows, select_rows, short_hash, video_path)

TASK = "describe_video"
USER_MESSAGE = "Describe this video."
# Headings the prompt requires, in order. Records missing any are kept but flagged.
HEADINGS = ["SPEECH", "ON-SCREEN TEXT", "PEOPLE", "VISUALS", "SOUND", "SEQUENCE"]


def missing_headings(text: str) -> list[str]:
    return [h for h in HEADINGS
            if not re.search(rf"^[#*\s]*{re.escape(h)}[*\s]*(:|$)", text, flags=re.M)]


def describe_one(row, cfg, backend, system_prompt, max_new, run_info, out_path,
                 failed_log) -> bool:
    vid = row["vid"]
    path = video_path(cfg, vid)
    try:
        reply = backend.generate(system_prompt, USER_MESSAGE, video=path, max_new_tokens=max_new)
        text = reply.text.strip()
    except Exception as e:
        print(f"FAIL {vid}: {str(e)[:200]}")
        log_failure(failed_log, vid, TASK, e)
        e = None
        backend.after_failure()
        return False

    missing = missing_headings(text)
    label_col = cfg["data"]["label_col"]
    extra = {k: v for k, v in reply.extra.items() if k != "raw_text"}   # the description is the text
    append_jsonl(out_path, {
        "vid": vid,
        "video_id": row.get("video_id"),
        "description": text,
        "missing_headings": missing,
        "human_label": row.get(label_col),
        **{c: row.get(c) for c in cfg["data"].get("extra_cols", []) if c != label_col},
        "video_size_mb": round(path.stat().st_size / 1024 / 1024, 2),
        "finish_reason": reply.finish_reason,
        "model_version": reply.model_version,
        **reply.usage,
        **extra,
        **run_info,
        "generated_at": now_iso(),
    })
    cut = "  CUT OFF at max_new_tokens" if reply.finish_reason == "LENGTH" else ""
    print(f"✓ {vid}: {len(text)} chars" + (f"  (missing headings: {missing})" if missing else "")
          + cut, flush=True)
    return True


def main():
    from src.backends import make_backend
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("gemini", "omni"),
                    help="model backend (default: describe_video.backend in the config, else gemini)")
    ap.add_argument("--model-path", help="local model folder (omni); overrides the config")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--ids", help="text file with one vid per line")
    ap.add_argument("--limit", type=int, help="only the first N rows (after --ids)")
    ap.add_argument("--dry-run", action="store_true", help="print prompt and run info; call no model")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg[TASK]
    backend = make_backend(args.backend or tcfg.get("backend", "gemini"), cfg, TASK, args.model_path)
    system_prompt = resolve(tcfg["prompt_template"]).read_text(encoding="utf-8").strip()
    max_new = int(tcfg.get("max_new_tokens", 2048))   # local models only

    settings = {
        "task": TASK,
        **backend.settings(video=True, max_new_tokens=max_new, schema=False),
        "prompt_hash": short_hash(system_prompt + "\n\n" + USER_MESSAGE),
    }
    run_id = short_hash(settings)
    run_info = {"run_id": run_id, **{k: v for k, v in settings.items() if k != "task"}}

    out_dir = resolve(tcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"describe_{backend.name}_{run_id}"
    out_path = out_dir / f"{stem}.jsonl"
    failed_log = out_dir / f"{stem}_failed.log"

    df = select_rows(load_dataset(cfg), args.ids, args.limit)
    cached = df[df["vid"].map(lambda v: video_path(cfg, v).exists())]
    done = {r["vid"] for r in read_jsonl(out_path) if r.get("description")}
    todo = cached[~cached["vid"].isin(done)]

    print(f"Run {run_id}  ->  {out_path.relative_to(resolve('.'))}")
    print(f"{len(df)} selected | {len(df) - len(cached)} not cached (run src.download_videos) | "
          f"{len(done & set(cached['vid']))} already done | {len(todo)} to describe\n")

    if args.dry_run:
        print("=" * 30 + " SYSTEM PROMPT " + "=" * 30)
        print(system_prompt)
        print("=" * 30 + " USER MESSAGE " + "=" * 31)
        print("[video]\n" + USER_MESSAGE)
        print("=" * 75)
        print(json.dumps(settings, indent=2, ensure_ascii=False))
        return

    meta_path = out_dir / f"{stem}.meta.json"
    if not meta_path.exists():
        meta_path.write_text(json.dumps({**settings, "run_id": run_id, "created_at": now_iso(),
                                         "system_prompt": system_prompt,
                                         "user_message": USER_MESSAGE},
                                        indent=2, ensure_ascii=False), encoding="utf-8")

    backend.load(need_schema=False)
    rows = todo.to_dict("records")
    ok = run_rows(rows, lambda r: describe_one(r, cfg, backend, system_prompt, max_new, run_info,
                                               out_path, failed_log), backend.workers(tcfg))

    print(f"\nDone: {ok} described, {len(rows) - ok} failed. Results: {out_path}")
    if len(rows) - ok:
        print(f"Failures logged to {failed_log}. Re-run the same command to retry them.")
    recs = read_jsonl(out_path)
    n_flag = sum(bool(r.get("missing_headings")) for r in recs)
    if n_flag:
        print(f"{n_flag} description(s) lack one or more required headings (field `missing_headings`).")
    n_cut = sum(r.get("finish_reason") in ("LENGTH", "MAX_TOKENS") for r in recs)
    if n_cut:
        print(f"{n_cut} description(s) were cut off by the output limit (finish_reason).")
    print(f"Next: python -m src.classify_text --descriptions {run_id}")


if __name__ == "__main__":
    main()
