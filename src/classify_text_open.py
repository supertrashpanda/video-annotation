"""Two-step pipeline, step 2 with a local open-weight text model (e.g. Qwen3-8B).

Same task as src.classify_text (Gemini): same prompt, codebook, examples, description
run, parsing rules and output format, imported from there so the two cannot drift
apart. Differences: the model runs locally with Hugging Face transformers (CPU or GPU),
one video at a time, greedy decoding, and there is no schema-constrained output: the
JSON is parsed from the reply (the last JSON object is used). A reply that cannot be
parsed is logged as a failure and retried on the next run.

Output goes to outputs/classify_text/ like the Gemini runs, so src.evaluate works the same.

Usage (from the repository root, on a compute node):
    python -m src.classify_text_open --descriptions <describe run_id> --dry-run
    python -m src.classify_text_open --descriptions <describe run_id> --ids data/splits/pilot20_ids.txt
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from src.classify_text import (TASK as GEMINI_TASK, USER_TEMPLATE, build_system_prompt,
                               category_key, find_description_run, parse_response, user_message)
from src.codebook import load_codebook, load_mutable
from src.common import (append_jsonl, load_config, log_failure, now_iso, read_jsonl, resolve,
                        select_rows, short_hash)
from src.omni_utils import extract_json

TASK = "classify_text_open"


def load_model(ocfg: dict):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK") or ocfg.get("cpu_threads") or 0)
    if threads:
        torch.set_num_threads(threads)
    device = ocfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, ocfg.get("dtype", "bfloat16"))
    local = resolve(ocfg["model_path"])
    path = str(local) if local.exists() else ocfg["model_path"]   # else a Hugging Face model id
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
    return {"model": model, "tokenizer": tok, "torch": torch, "device": device}


def generate(bundle: dict, system_prompt: str, msg: str, ocfg: dict) -> dict:
    model, tok, torch = bundle["model"], bundle["tokenizer"], bundle["torch"]
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": msg}]
    kwargs = {}
    if ocfg.get("enable_thinking") is not None:   # Qwen3 chat template switch
        kwargs["enable_thinking"] = bool(ocfg["enable_thinking"])
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
    inputs = tok(text, return_tensors="pt").to(bundle["device"])
    n_in = int(inputs["input_ids"].shape[1])
    max_new = int(ocfg.get("max_new_tokens", 1024))
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, do_sample=False, max_new_tokens=max_new,
                             temperature=None, top_p=None, top_k=None)
    new_ids = out[0, n_in:]
    n_out = int(new_ids.shape[0])
    reply = tok.decode(new_ids, skip_special_tokens=True).strip()
    return {"text": reply, "prompt_tokens": n_in, "output_tokens": n_out,
            "total_tokens": n_in + n_out, "seconds": round(time.time() - t0, 1),
            "finish_reason": "LENGTH" if n_out >= max_new else "STOP"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--descriptions", required=True,
                    help="description run file (.jsonl) or its run_id, from src.describe_video")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--ids", help="text file with one vid per line")
    ap.add_argument("--limit", type=int, help="only the first N videos (after --ids)")
    ap.add_argument("--model-path", help="local model folder or Hugging Face id; overrides config")
    ap.add_argument("--dry-run", action="store_true", help="print prompt and run info, load no model")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg[GEMINI_TASK]          # prompt, codebook, examples: shared with the Gemini run
    ocfg = dict(cfg[TASK])           # model and decoding
    if args.model_path:
        ocfg["model_path"] = args.model_path
    model_name = Path(ocfg["model_path"]).name

    codebook = load_codebook(tcfg["codebook"])
    mutable_path = tcfg.get("mutable_prompt")
    mutable = load_mutable(mutable_path, codebook) if mutable_path else {}
    template = resolve(tcfg["prompt_template"]).read_text(encoding="utf-8")
    system_prompt = build_system_prompt(template, codebook, mutable)

    desc_file = find_description_run(args.descriptions, cfg)
    desc_recs = [r for r in read_jsonl(desc_file) if r.get("description")]
    if not desc_recs:
        raise SystemExit(f"No descriptions in {desc_file}")

    settings = {
        "task": GEMINI_TASK,
        "backend": "transformers",
        "model": model_name,
        "dtype": ocfg.get("dtype", "bfloat16"),
        "decoding": "greedy",
        "enable_thinking": ocfg.get("enable_thinking"),
        "max_new_tokens": int(ocfg.get("max_new_tokens", 1024)),
        "prompt_hash": short_hash(system_prompt + "\n\n" + USER_TEMPLATE),
        "codebook": codebook.name,
        "codebook_hash": codebook.hash,
        "mutable_prompt": str(mutable_path) if mutable_path else None,
        "mutable_hash": short_hash(mutable.get("examples") or "") if mutable else None,
        "description_run_id": desc_recs[0].get("run_id"),
        "description_model": desc_recs[0].get("model"),
    }
    run_id = short_hash(settings)
    run_info = {"run_id": run_id, **{k: v for k, v in settings.items() if k != "task"}}

    out_dir = resolve(tcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{codebook.name}_{model_name}_{run_id}"
    out_path = out_dir / f"{stem}.jsonl"
    failed_log = out_dir / f"{stem}_failed.log"

    import pandas as pd
    df = select_rows(pd.DataFrame(desc_recs).drop_duplicates("vid", keep="last"), args.ids, args.limit)
    done = {r["vid"] for r in read_jsonl(out_path) if r.get("pred_label")}
    todo = df[~df["vid"].isin(done)]

    print(f"Run {run_id}  ->  {out_path.relative_to(resolve('.'))}")
    print(f"Descriptions: {desc_file.name} ({len(desc_recs)} videos)")
    print(f"{len(df)} selected | {len(done & set(df['vid']))} already done | {len(todo)} to classify\n")

    if args.dry_run:
        print("=" * 30 + " SYSTEM PROMPT " + "=" * 30)
        print(system_prompt)
        print("=" * 30 + " USER MESSAGE " + "=" * 31)
        ex = (todo if len(todo) else df).iloc[0]
        print(user_message(ex.get(cfg["data"].get("desc_col", "desc")), ex["description"]))
        print("=" * 75)
        print(json.dumps(settings, indent=2, ensure_ascii=False))
        return

    meta_path = out_dir / f"{stem}.meta.json"
    if not meta_path.exists():
        meta_path.write_text(json.dumps({**settings, "run_id": run_id, "created_at": now_iso(),
                                         "model_path": str(ocfg["model_path"]),
                                         "system_prompt": system_prompt, "user_message": USER_TEMPLATE,
                                         "codebook_path": str(codebook.path),
                                         "description_file": str(desc_file)},
                                        indent=2, ensure_ascii=False), encoding="utf-8")

    bundle = load_model(ocfg)
    print(f"Model loaded on {bundle['device']} ({bundle['torch'].get_num_threads()} threads)\n")
    ok = 0
    for i, rec in enumerate(todo.to_dict("records"), 1):
        vid = rec["vid"]
        try:
            msg = user_message(rec.get(cfg["data"].get("desc_col", "desc")), rec["description"])
            resp = generate(bundle, system_prompt, msg, ocfg)
            try:
                clean = json.dumps(extract_json(resp["text"]), ensure_ascii=False)
            except json.JSONDecodeError:
                raise RuntimeError(f"reply is not valid JSON: {resp['text'][:300]!r}")
            pred = parse_response(clean, codebook)
        except Exception as e:
            print(f"FAIL {vid}: {str(e)[:300]}")
            log_failure(failed_log, vid, TASK, e)
            continue
        append_jsonl(out_path, {
            "vid": vid,
            "video_id": rec.get("video_id"),
            "pred_label": pred["label"],
            "n_positive": pred["n_positive"],
            "categories": pred["categories"],
            "reasoning": pred["categories"].get(category_key(pred["label"]), {}).get("evidence"),
            "raw_reply": resp["text"],
            "human_label": rec.get("human_label"),
            **{c: rec.get(c) for c in cfg["data"].get("extra_cols", [])
               if c != cfg["data"]["label_col"]},
            "description_missing_headings": rec.get("missing_headings"),
            "finish_reason": resp["finish_reason"],
            "prompt_tokens": resp["prompt_tokens"], "output_tokens": resp["output_tokens"],
            "thinking_tokens": None, "total_tokens": resp["total_tokens"],
            "seconds": resp["seconds"],
            **run_info,
            "generated_at": now_iso(),
        })
        ok += 1
        mark = "✓" if pred["label"] == rec.get("human_label") else "·"
        print(f"[{i}/{len(todo)}] {mark} {vid}: {pred['label']}  (human: {rec.get('human_label')})"
              f"  {resp['seconds']}s", flush=True)

    print(f"\nDone: {ok} classified, {len(todo) - ok} failed. Results: {out_path}")
    recs = read_jsonl(out_path)
    if recs:
        acc = sum(r["pred_label"] == r["human_label"] for r in recs) / len(recs)
        bad = sum(r["n_positive"] != 1 for r in recs)
        print(f"Raw agreement with human labels so far: {acc:.1%} (n={len(recs)}); "
              f"{bad} with no or several categories marked 1")


if __name__ == "__main__":
    main()
