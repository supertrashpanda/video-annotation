"""Two-step pipeline, step 2 with a local open-weight text model (e.g. Qwen3-8B).

Same classification as src.classify_text (Gemini) and src.classify_video (single
step): same prompt, codebook, examples, clarifications, output (reasoning ->
subcategory -> label) and label checks, imported from there. Differences: the model
runs locally with Hugging Face transformers (CPU or GPU), one video at a time, greedy
decoding. With `constrained_decoding: true` (default) the reply is constrained to the
same JSON schema as Gemini's (src.constrained, lm-format-enforcer): reasoning ->
subcategory -> label, label and subcategory limited to the codebook, so every reply
names exactly one category. Without it the JSON is parsed from free text (the last JSON
object is used). A reply that still cannot be parsed or checked (e.g. cut off by
max_new_tokens) is logged as a failure and retried on the next run.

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

from src.classify_text import (TASK as STEP2_TASK, USER_TEMPLATE, load_descriptions, make_record,
                               print_result, shared_settings, shared_setup, summary, user_message)
from src.common import append_jsonl, load_config, log_failure, now_iso, read_jsonl, resolve, short_hash
from src.omni_utils import OmniResponse, extract_json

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
    bundle = {"model": model, "tokenizer": tok, "torch": torch, "device": device,
              "constraint_data": None}
    if ocfg.get("constrained_decoding", True):
        from src import constrained
        t0 = time.time()
        bundle["constraint_data"] = constrained.tokenizer_data(
            tok, getattr(model.generation_config, "eos_token_id", None))
        print(f"Constrained decoding ({constrained.LIBRARY}): tokenizer prepared in "
              f"{time.time() - t0:.0f}s")
    return bundle


def generate(bundle: dict, system_prompt: str, msg: str, ocfg: dict,
             schema: dict | None = None) -> dict:
    model, tok, torch = bundle["model"], bundle["tokenizer"], bundle["torch"]
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": msg}]
    kwargs = {}
    if ocfg.get("enable_thinking") is not None:   # Qwen3 chat template switch
        kwargs["enable_thinking"] = bool(ocfg["enable_thinking"])
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
    inputs = tok(text, return_tensors="pt").to(bundle["device"])
    n_in = int(inputs["input_ids"].shape[1])
    max_new = int(ocfg.get("max_new_tokens", 1024))
    gen = {}
    if schema is not None and bundle.get("constraint_data") is not None:
        from src import constrained
        gen["prefix_allowed_tokens_fn"] = constrained.prefix_allowed_tokens_fn(
            bundle["constraint_data"], schema)
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, do_sample=False, max_new_tokens=max_new,
                             temperature=None, top_p=None, top_k=None, **gen)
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

    from src.classify_video import json_schema, parse_response
    cfg = load_config(args.config)
    ocfg = dict(cfg[TASK])
    if args.model_path:
        ocfg["model_path"] = args.model_path
    model_name = Path(ocfg["model_path"]).name
    s = shared_setup(cfg)
    desc_file, desc_recs, df = load_descriptions(args.descriptions, cfg, args.ids, args.limit)

    settings = {"task": STEP2_TASK, "backend": "transformers", "model": model_name,
                "dtype": ocfg.get("dtype", "bfloat16"), "decoding": "greedy",
                "enable_thinking": ocfg.get("enable_thinking"),
                "max_new_tokens": int(ocfg.get("max_new_tokens", 1024)),
                **shared_settings(s, desc_recs)}
    constrained_on = bool(ocfg.get("constrained_decoding", True))
    if constrained_on:   # added only when on, so earlier unconstrained runs keep their run_id
        settings["constrained_decoding"] = "lm-format-enforcer"
    schema = json_schema(s["codebook"], s["include_reasoning"], s["include_subcategory"]) \
        if constrained_on else None
    run_id = short_hash(settings)
    run_info = {"run_id": run_id, **{k: v for k, v in settings.items() if k != "task"}}

    out_dir = resolve(cfg[STEP2_TASK]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{s['codebook'].name}_{model_name}_{run_id}"
    out_path = out_dir / f"{stem}.jsonl"
    failed_log = out_dir / f"{stem}_failed.log"
    done = {r["vid"] for r in read_jsonl(out_path) if r.get("pred_label")}
    todo = df[~df["vid"].isin(done)]

    print(f"Run {run_id}  ->  {out_path.relative_to(resolve('.'))}")
    print(f"Descriptions: {desc_file.name} ({len(desc_recs)} videos)")
    print(f"{len(df)} selected | {len(done & set(df['vid']))} already done | {len(todo)} to classify\n")

    if args.dry_run:
        print("=" * 30 + " SYSTEM PROMPT " + "=" * 30)
        print(s["system_prompt"])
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
                                         "system_prompt": s["system_prompt"],
                                         "user_message": USER_TEMPLATE,
                                         "codebook_path": str(s["codebook"].path),
                                         "description_file": str(desc_file)},
                                        indent=2, ensure_ascii=False), encoding="utf-8")

    bundle = load_model(ocfg)
    print(f"Model loaded on {bundle['device']} ({bundle['torch'].get_num_threads()} threads)\n")
    ok = 0
    for i, rec in enumerate(todo.to_dict("records"), 1):
        try:
            msg = user_message(rec.get(cfg["data"].get("desc_col", "desc")), rec["description"])
            resp = generate(bundle, s["system_prompt"], msg, ocfg, schema)
            try:
                clean = json.dumps(extract_json(resp["text"]), ensure_ascii=False)
            except json.JSONDecodeError:
                raise RuntimeError(f"reply is not valid JSON: {resp['text'][:300]!r}")
            pred = parse_response(OmniResponse(text=clean), s["codebook"], s["include_reasoning"],
                                  s["include_subcategory"])
        except Exception as e:
            print(f"FAIL {rec['vid']}: {str(e)[:300]}")
            log_failure(failed_log, rec["vid"], TASK, e)
            continue
        append_jsonl(out_path, make_record(rec, pred, cfg, {
            "raw_reply": resp["text"], "finish_reason": resp["finish_reason"],
            "prompt_tokens": resp["prompt_tokens"], "output_tokens": resp["output_tokens"],
            "thinking_tokens": None, "total_tokens": resp["total_tokens"],
            "seconds": resp["seconds"], **run_info}))
        ok += 1
        print_result(rec, pred, prefix=f"[{i}/{len(todo)}] ")

    print(f"\nDone: {ok} classified, {len(todo) - ok} failed. Results: {out_path}")
    summary(out_path)


if __name__ == "__main__":
    main()
