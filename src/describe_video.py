"""Two-step pipeline, step 1: describe each video in text with Gemini.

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

Usage (from the repository root):
    export GEMINI_API_KEY="..."
    python -m src.describe_video --dry-run
    python -m src.describe_video --ids data/splits/pilot20_ids.txt
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.common import (append_jsonl, load_config, load_dataset, log_failure, now_iso,
                        read_jsonl, resolve, select_rows, short_hash, video_path)

TASK = "describe_video"
USER_MESSAGE = "Describe this video."
# Headings the prompt requires, in order. Records missing any are kept but flagged.
HEADINGS = ["SPEECH", "ON-SCREEN TEXT", "PEOPLE", "VISUALS", "SOUND", "SEQUENCE"]


def missing_headings(text: str) -> list[str]:
    return [h for h in HEADINGS
            if not re.search(rf"^[#*\s]*{re.escape(h)}[*\s]*(:|$)", text, flags=re.M)]


def task_model(cfg: dict, task: str) -> str:
    """A task section may set its own `model`; otherwise gemini.model is used."""
    return cfg[task].get("model") or cfg["gemini"]["model"]


def describe_one(row, cfg, client, model, gen_config, run_info, out_path, failed_log) -> bool:
    from src import gemini_utils as gu
    vid = row["vid"]
    path = video_path(cfg, vid)
    gcfg = cfg["gemini"]
    try:
        with gu.video_part(client, path, gcfg.get("inline_limit_mb", 18)) as vpart:
            resp = gu.generate(client, model, [vpart, USER_MESSAGE], gen_config,
                               gcfg.get("max_retries", 5))
        text = (resp.text or "").strip()
        if not text:
            raise RuntimeError(f"empty response (finish_reason={gu.finish_reason(resp)})")
    except Exception as e:
        print(f"FAIL {vid}: {str(e)[:200]}")
        log_failure(failed_log, vid, TASK, e)
        return False

    missing = missing_headings(text)
    label_col = cfg["data"]["label_col"]
    append_jsonl(out_path, {
        "vid": vid,
        "video_id": row.get("video_id"),
        "description": text,
        "missing_headings": missing,
        "human_label": row.get(label_col),
        **{c: row.get(c) for c in cfg["data"].get("extra_cols", []) if c != label_col},
        "video_size_mb": round(path.stat().st_size / 1024 / 1024, 2),
        "finish_reason": gu.finish_reason(resp),
        "model_version": getattr(resp, "model_version", None),
        **gu.usage(resp),
        **run_info,
        "generated_at": now_iso(),
    })
    print(f"✓ {vid}: {len(text)} chars" + (f"  (missing headings: {missing})" if missing else ""))
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--ids", help="text file with one vid per line")
    ap.add_argument("--limit", type=int, help="only the first N rows (after --ids)")
    ap.add_argument("--dry-run", action="store_true", help="print prompt and run info, make no API calls")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tcfg, gcfg = cfg[TASK], cfg["gemini"]
    model = task_model(cfg, TASK)
    system_prompt = resolve(tcfg["prompt_template"]).read_text(encoding="utf-8").strip()

    from src.gemini_utils import thinking_settings
    settings = {
        "task": TASK,
        "model": model,
        "temperature": gcfg.get("temperature", 0.0),
        "seed": gcfg.get("seed"),
        "thinking": thinking_settings(gcfg),
        "media_resolution": gcfg.get("media_resolution"),
        "prompt_hash": short_hash(system_prompt + "\n\n" + USER_MESSAGE),
    }
    run_id = short_hash(settings)
    run_info = {"run_id": run_id, **{k: v for k, v in settings.items() if k != "task"}}

    out_dir = resolve(tcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"describe_{model}_{run_id}"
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

    from src import gemini_utils as gu
    client = gu.make_client()
    gen_config = gu.build_generation_config(gcfg, system_prompt)  # free text, no schema

    ok = 0
    rows = todo.to_dict("records")
    with ThreadPoolExecutor(max_workers=tcfg.get("workers", 4)) as pool:
        futs = [pool.submit(describe_one, r, cfg, client, model, gen_config, run_info,
                            out_path, failed_log) for r in rows]
        for i, f in enumerate(as_completed(futs), 1):
            ok += bool(f.result())
            if i % 50 == 0:
                print(f"── progress {i}/{len(rows)}, {ok} ok")

    print(f"\nDone: {ok} described, {len(rows) - ok} failed. Results: {out_path}")
    if len(rows) - ok:
        print(f"Failures logged to {failed_log}. Re-run the same command to retry them.")
    n_flag = sum(bool(r.get("missing_headings")) for r in read_jsonl(out_path))
    if n_flag:
        print(f"{n_flag} description(s) lack one or more required headings (field `missing_headings`).")
    print(f"Next: python -m src.classify_text --descriptions {run_id}")


if __name__ == "__main__":
    main()
