"""Two-step pipeline, step 2: classify each video from its title and text description.

Reads a description run written by src.describe_video, sends the post title and the
description to Gemini with the classification prompt (prompts/classify_text.md, filled
with the same codebook and examples as src.classify_video), and writes one record per
video to outputs/classify_text/<codebook>_<model>_<run_id>.jsonl.

The model returns one entry per category ({"evidence": ..., "label": 0/1}). A video
belongs to exactly one category, so exactly one label should be 1:
  - exactly one 1   -> pred_label is that category
  - no 1            -> pred_label "none"
  - more than one 1 -> pred_label "multiple"
"none" and "multiple" are kept as records and count as errors in src.evaluate; the
field `n_positive` gives the number of 1s.

The run_id covers the model and decoding settings, the prompt, the codebook and the
description run_id, so step-2 results are tied to the descriptions they used.

Usage (from the repository root):
    export GEMINI_API_KEY="..."
    python -m src.classify_text --descriptions <describe run_id> --dry-run
    python -m src.classify_text --descriptions <describe run_id> --ids data/splits/pilot20_ids.txt
    python -m src.evaluate <classify_text run_id> --ids data/splits/pilot20_ids.txt
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.classify_video import load_mutable
from src.codebook import Codebook, load_codebook
from src.common import (append_jsonl, load_config, log_failure, now_iso, read_jsonl, resolve,
                        select_rows, short_hash)
from src.describe_video import task_model

TASK = "classify_text"
NONE, MULTIPLE = "none", "multiple"
USER_TEMPLATE = "Title: {desc}\n\nDescription:\n{description}"


def category_key(name: str) -> str:
    """'party-line propaganda' -> 'party_line_propaganda'."""
    return re.sub(r"[^0-9a-z]+", "_", name.lower()).strip("_")


def build_system_prompt(template: str, codebook: Codebook, mutable: dict) -> str:
    for ph in ("{codebook}", "{examples}"):
        if ph not in template:
            raise ValueError(f"Prompt template has no {ph} placeholder.")
    missing = [k for k in map(category_key, codebook.label_names) if f'"{k}"' not in template]
    if missing:
        raise ValueError(f"Prompt template does not name the output keys {missing}.")
    return (template.replace("{codebook}", codebook.render())
            .replace("{examples}", (mutable.get("examples") or "").strip() or "(none)")
            .strip())


def user_message(desc, description: str) -> str:
    desc = " ".join(str(desc or "").split()) or "(no title)"
    return USER_TEMPLATE.replace("{desc}", desc).replace("{description}", description.strip())


def response_schema(codebook: Codebook):
    from google.genai import types
    keys = [category_key(n) for n in codebook.label_names]
    entry = types.Schema(
        type=types.Type.OBJECT,
        properties={"evidence": types.Schema(type=types.Type.STRING),
                    "label": types.Schema(type=types.Type.INTEGER, minimum=0, maximum=1)},
        required=["evidence", "label"], property_ordering=["evidence", "label"])
    return types.Schema(type=types.Type.OBJECT, properties={k: entry for k in keys},
                        required=keys, property_ordering=keys)


def parse_response(text: str, codebook: Codebook) -> dict:
    if not text:
        raise RuntimeError("empty response")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise RuntimeError(f"response is not valid JSON: {text[:200]!r}")
    per, positive = {}, []
    for name in codebook.label_names:
        key = category_key(name)
        item = data.get(key)
        if not isinstance(item, dict) or str(item.get("label")).strip() not in ("0", "1"):
            raise RuntimeError(f"missing or invalid entry for {key!r}: {item!r}")
        lab = int(str(item["label"]).strip())
        per[key] = {"evidence": item.get("evidence"), "label": lab}
        if lab == 1:
            positive.append(name)
    pred = positive[0] if len(positive) == 1 else (NONE if not positive else MULTIPLE)
    return {"label": pred, "n_positive": len(positive), "categories": per}


def find_description_run(arg: str, cfg: dict) -> Path:
    p = Path(arg)
    if p.suffix == ".jsonl" and p.exists():
        return p
    hits = sorted(resolve(cfg["describe_video"]["output_dir"]).glob(f"*{arg}*.jsonl"))
    if len(hits) != 1:
        raise SystemExit(f"{'No' if not hits else 'Several'} description runs match {arg!r}"
                         + "".join(f"\n  {h}" for h in hits))
    return hits[0]


def classify_one(rec, cfg, client, model, gen_config, codebook, run_info, out_path,
                 failed_log) -> bool:
    from src import gemini_utils as gu
    vid = rec["vid"]
    try:
        msg = user_message(rec.get(cfg["data"].get("desc_col", "desc")), rec["description"])
        resp = gu.generate(client, model, [msg], gen_config, cfg["gemini"].get("max_retries", 5))
        if not resp.text:
            raise RuntimeError(f"empty response (finish_reason={gu.finish_reason(resp)})")
        pred = parse_response(resp.text, codebook)
    except Exception as e:
        print(f"FAIL {vid}: {str(e)[:200]}")
        log_failure(failed_log, vid, TASK, e)
        return False

    label_col = cfg["data"]["label_col"]
    append_jsonl(out_path, {
        "vid": vid,
        "video_id": rec.get("video_id"),
        "pred_label": pred["label"],
        "n_positive": pred["n_positive"],
        "categories": pred["categories"],
        # evidence of the chosen category, in the place evaluate.py looks for reasoning
        "reasoning": pred["categories"].get(category_key(pred["label"]), {}).get("evidence"),
        "human_label": rec.get("human_label"),
        **{c: rec.get(c) for c in cfg["data"].get("extra_cols", []) if c != label_col},
        "description_missing_headings": rec.get("missing_headings"),
        "finish_reason": gu.finish_reason(resp),
        "model_version": getattr(resp, "model_version", None),
        **gu.usage(resp),
        **run_info,
        "generated_at": now_iso(),
    })
    mark = "✓" if pred["label"] == rec.get("human_label") else "·"
    print(f"{mark} {vid}: {pred['label']}  (human: {rec.get('human_label')})")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--descriptions", required=True,
                    help="description run file (.jsonl) or its run_id, from src.describe_video")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--ids", help="text file with one vid per line")
    ap.add_argument("--limit", type=int, help="only the first N videos (after --ids)")
    ap.add_argument("--dry-run", action="store_true", help="print prompt and run info, make no API calls")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tcfg, gcfg = cfg[TASK], cfg["gemini"]
    model = task_model(cfg, TASK)

    codebook = load_codebook(tcfg["codebook"])
    mutable_path = tcfg.get("mutable_prompt")
    mutable = load_mutable(mutable_path, codebook) if mutable_path else {}
    template = resolve(tcfg["prompt_template"]).read_text(encoding="utf-8")
    system_prompt = build_system_prompt(template, codebook, mutable)

    desc_file = find_description_run(args.descriptions, cfg)
    desc_recs = [r for r in read_jsonl(desc_file) if r.get("description")]
    if not desc_recs:
        raise SystemExit(f"No descriptions in {desc_file}")
    desc_run_id = desc_recs[0].get("run_id")

    from src.gemini_utils import thinking_settings
    settings = {
        "task": TASK,
        "model": model,
        "temperature": gcfg.get("temperature", 0.0),
        "seed": gcfg.get("seed"),
        "thinking": thinking_settings(gcfg),
        "prompt_hash": short_hash(system_prompt + "\n\n" + USER_TEMPLATE),
        "codebook": codebook.name,
        "codebook_hash": codebook.hash,
        "mutable_prompt": str(mutable_path) if mutable_path else None,
        "mutable_hash": short_hash(mutable.get("examples") or "") if mutable else None,
        "description_run_id": desc_run_id,
        "description_model": desc_recs[0].get("model"),
    }
    run_id = short_hash(settings)
    run_info = {"run_id": run_id, **{k: v for k, v in settings.items() if k != "task"}}

    out_dir = resolve(tcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{codebook.name}_{model}_{run_id}"
    out_path = out_dir / f"{stem}.jsonl"
    failed_log = out_dir / f"{stem}_failed.log"

    # Select videos among those that have a description (latest record per vid).
    import pandas as pd
    df = pd.DataFrame(desc_recs).drop_duplicates("vid", keep="last")
    df = select_rows(df, args.ids, args.limit)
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
                                         "system_prompt": system_prompt, "user_message": USER_TEMPLATE,
                                         "codebook_path": str(codebook.path),
                                         "description_file": str(desc_file)},
                                        indent=2, ensure_ascii=False), encoding="utf-8")

    from src import gemini_utils as gu
    client = gu.make_client()
    gen_config = gu.build_generation_config(gcfg, system_prompt, response_schema(codebook))

    ok = 0
    rows = todo.to_dict("records")
    with ThreadPoolExecutor(max_workers=tcfg.get("workers", 4)) as pool:
        futs = [pool.submit(classify_one, r, cfg, client, model, gen_config, codebook, run_info,
                            out_path, failed_log) for r in rows]
        for i, f in enumerate(as_completed(futs), 1):
            ok += bool(f.result())
            if i % 50 == 0:
                print(f"── progress {i}/{len(rows)}, {ok} ok")

    print(f"\nDone: {ok} classified, {len(rows) - ok} failed. Results: {out_path}")
    if len(rows) - ok:
        print(f"Failures logged to {failed_log}. Re-run the same command to retry them.")
    recs = read_jsonl(out_path)
    if recs:
        acc = sum(r["pred_label"] == r["human_label"] for r in recs) / len(recs)
        bad = sum(r["n_positive"] != 1 for r in recs)
        print(f"Raw agreement with human labels so far: {acc:.1%} (n={len(recs)}); "
              f"{bad} with no or several categories marked 1")


if __name__ == "__main__":
    main()
