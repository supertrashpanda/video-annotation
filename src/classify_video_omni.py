"""Single-step video classification with a local open-weight model (Qwen2.5-Omni).

Same task, prompt, codebook, splits and output format as src.classify_video (Gemini);
it imports the prompt builder and the label checks from there, so the two pipelines
cannot drift apart. Differences: the model runs locally on a GPU, one video at a time,
greedy decoding, and there is no schema-constrained output (the JSON is parsed from the
reply; the last JSON object is used). Output goes to the same outputs/classify_video/ folder.

Usage (from the repository root, on a GPU node):
    python -m src.classify_video_omni --dry-run
    python -m src.classify_video_omni --ids data/splits/pilot20_ids.txt --limit 5
"""
from __future__ import annotations

import argparse
import json

from src import omni_utils as ou
from src.classify_video import (TASK, TITLE_TEMPLATE, USER_MESSAGE,
                                build_system_prompt, load_mutable, parse_response, user_message)
from src.codebook import load_codebook
from src.common import (append_jsonl, load_config, load_dataset, log_failure, now_iso,
                        read_jsonl, resolve, select_rows, short_hash, video_path)


def classify_one(row, cfg, bundle, model, system_prompt, ocfg, codebook, include_reasoning,
                 include_subcategory, include_desc, run_info, out_path, failed_log) -> bool:
    vid = row["vid"]
    path = video_path(cfg, vid)
    try:
        msg = user_message(row.get(cfg["data"].get("desc_col", "desc")), include_desc)
        resp = ou.generate(bundle, path, system_prompt, msg, ocfg)
        if not resp.text:
            raise RuntimeError(f"empty response (finish_reason={resp.finish_reason_name})")
        # parse_response expects a clean JSON string; take the last JSON object in the reply.
        try:
            clean = json.dumps(ou.extract_json(resp.text), ensure_ascii=False)
        except json.JSONDecodeError:
            raise RuntimeError(f"response is not valid JSON: {resp.text[:200]!r}")
        resp_for_parse = ou.OmniResponse(text=clean)
        pred = parse_response(resp_for_parse, codebook, include_reasoning, include_subcategory)
    except Exception as e:
        print(f"FAIL {vid}: {str(e)[:200]}")
        log_failure(failed_log, vid, TASK, e)
        e = None
        ou.free_gpu_memory()      # after an out-of-memory error, do not let it hit the next video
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
        "finish_reason": resp.finish_reason_name,
        "model_version": resp.model_version,
        "raw_text": resp.text,                   # unparsed reply, kept for checking
        **resp.usage(),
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
    ap.add_argument("--omni-config", default="config_omni.yaml")
    ap.add_argument("--ids", help="text file with one vid per line")
    ap.add_argument("--limit", type=int, help="only the first N rows (after --ids)")
    ap.add_argument("--dry-run", action="store_true", help="print prompt and run info, do not load the model")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ocfg = load_config(args.omni_config)["omni"]
    tcfg = cfg[TASK]
    model = ocfg["name"]
    include_reasoning = bool(tcfg.get("include_reasoning", True))
    include_desc = bool(tcfg.get("include_desc", True))

    codebook = load_codebook(tcfg["codebook"])
    include_subcategory = bool(tcfg.get("include_subcategory", True)) and codebook.has_subcategories
    template = resolve(tcfg["prompt_template"]).read_text(encoding="utf-8")
    mutable_path = tcfg.get("mutable_prompt")
    mutable = load_mutable(mutable_path, codebook) if mutable_path else {}
    system_prompt = build_system_prompt(template, codebook, mutable, include_reasoning,
                                        include_subcategory, include_desc)
    user_template = (TITLE_TEMPLATE if include_desc else "") + USER_MESSAGE

    settings = {
        "task": TASK, "model": model, "backend": "omni_local", "do_sample": False,
        "max_new_tokens": ocfg.get("max_new_tokens", 512),
        "use_audio_in_video": bool(ocfg.get("use_audio_in_video", False)),
        "fps": ocfg.get("fps", 1), "max_frames": ocfg.get("max_frames"),
        "max_pixels": ocfg.get("max_pixels"), "dtype": "bfloat16",
        "include_reasoning": include_reasoning, "include_subcategory": include_subcategory,
        "shots": 0,
        "prompt_hash": short_hash(system_prompt + "\n\n" + user_template),
        "codebook": codebook.name, "codebook_hash": codebook.hash,
        "mutable_prompt": str(mutable_path) if mutable_path else None,
        "mutable_hash": short_hash(mutable) if mutable else None,
    }
    if include_desc:
        settings["include_desc"] = True
    run_id = short_hash(settings)
    run_info = {"run_id": run_id, **{k: v for k, v in settings.items() if k != "task"}}

    out_dir = resolve(tcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{codebook.name}_{model}_{run_id}"
    out_path, failed_log = out_dir / f"{stem}.jsonl", out_dir / f"{stem}_failed.log"

    df = select_rows(load_dataset(cfg), args.ids, args.limit)
    cached = df[df["vid"].map(lambda v: video_path(cfg, v).exists())]
    done = {r["vid"] for r in read_jsonl(out_path) if r.get("pred_label")}
    todo = cached[~cached["vid"].isin(done)]
    print(f"Run {run_id}  ->  {out_path.relative_to(resolve('.'))}")
    print(f"{len(df)} selected | {len(df) - len(cached)} not cached | "
          f"{len(done & set(cached['vid']))} already done | {len(todo)} to classify\n")

    if args.dry_run:
        print("=" * 30 + " SYSTEM PROMPT " + "=" * 30)
        print(system_prompt)
        print("=" * 75)
        print(json.dumps(settings, indent=2, ensure_ascii=False))
        return

    meta_path = out_dir / f"{stem}.meta.json"
    if not meta_path.exists():
        meta_path.write_text(json.dumps({**settings, "run_id": run_id, "created_at": now_iso(),
                                         "system_prompt": system_prompt, "user_message": user_template,
                                         "codebook_path": str(codebook.path)},
                                        indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Loading {ocfg['model_path']} ...")
    bundle = ou.load_model(ocfg)
    ok, rows = 0, todo.to_dict("records")
    for i, r in enumerate(rows, 1):             # sequential: one model on one GPU
        ok += bool(classify_one(r, cfg, bundle, model, system_prompt, ocfg, codebook,
                                include_reasoning, include_subcategory, include_desc,
                                run_info, out_path, failed_log))
        if i % 25 == 0:
            print(f"── progress {i}/{len(rows)}, {ok} ok")
    print(f"\nDone: {ok} classified, {len(rows) - ok} failed. Results: {out_path}")
    if len(rows) - ok:
        print(f"Failures logged to {failed_log}. Re-run the same command to retry them.")
    recs = read_jsonl(out_path)
    if recs:
        print(f"Raw agreement with human labels so far: "
              f"{sum(r['pred_label'] == r['human_label'] for r in recs) / len(recs):.1%} (n={len(recs)})")


if __name__ == "__main__":
    main()
