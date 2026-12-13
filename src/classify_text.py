"""Two-step pipeline, step 2: classify each video from its text description and title.

The classification is identical to the single-step pipeline (src.classify_video): the
same prompt template, codebook, examples, clarifications, output format (reasoning ->
subcategory -> label, one category), JSON schema and parsing, all imported from
src.classify_video and configured in its `classify_video` config section. The only
difference is the input: instead of the video and its title, the model receives the
text description written in step 1 (src.describe_video) and the title. The template's
input wording comes from input mode "description+title".

Output: outputs/classify_text/<codebook>_<model>_<run_id>.jsonl, with the same record
fields as single-step runs, so src.evaluate treats both alike. The run_id covers the
same settings as single-step plus the step-1 run_id.

Backends (src.backends): gemini (default), omni (Qwen2.5-Omni with text input only) or
text_lm (a local text-only model such as Qwen3-8B). The output is constrained to the same
schema for all of them (reasoning -> subcategory -> label, one category).

Usage (from the repository root):
    export GEMINI_API_KEY="..."
    python -m src.classify_text --descriptions <describe run_id> --dry-run
    python -m src.classify_text --descriptions <describe run_id> --ids data/splits/pilot20_ids.txt
    python -m src.classify_text --backend omni --descriptions <describe run_id> --ids ...
    python -m src.classify_text --backend text_lm --model-path /path/to/Qwen3-8B --descriptions ...
    python -m src.evaluate <classify_text run_id> --ids data/splits/pilot20_ids.txt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src import loops
from src.codebook import load_codebook, load_mutable
from src.common import (append_jsonl, load_config, log_failure, now_iso, read_jsonl, resolve,
                        run_rows, select_rows, short_hash)

TASK = "classify_text"
SHARED = "classify_video"      # config section holding the shared classification settings
MODE = "description+title"
USER_TEMPLATE = ("Title posted with the video: {desc}\n\n"
                 "Description of the video:\n{description}\n\n"
                 "Read this description and classify the video according to the codebook.")


def user_message(desc, description: str) -> str:
    desc = " ".join(str(desc or "").split()) or "(no title)"
    return USER_TEMPLATE.replace("{desc}", desc).replace("{description}", description.strip())


def shared_setup(cfg: dict) -> dict:
    """Codebook, prompt and output options exactly as the single-step pipeline builds them."""
    from src.classify_video import build_system_prompt
    scfg = cfg[SHARED]
    codebook = load_codebook(scfg["codebook"])
    include_reasoning = bool(scfg.get("include_reasoning", True))
    include_subcategory = bool(scfg.get("include_subcategory", True)) and codebook.has_subcategories
    mutable_path = scfg.get("mutable_prompt")
    mutable = load_mutable(mutable_path, codebook) if mutable_path else {}
    template = resolve(scfg["prompt_template"]).read_text(encoding="utf-8")
    system_prompt = build_system_prompt(template, codebook, mutable, include_reasoning,
                                        include_subcategory, mode=MODE)
    return {"codebook": codebook, "include_reasoning": include_reasoning,
            "include_subcategory": include_subcategory, "mutable_path": mutable_path,
            "mutable": mutable, "system_prompt": system_prompt}


def shared_settings(s: dict, desc_recs: list[dict], loop_rule: dict | None = None) -> dict:
    """Run-signature entries shared by the Gemini and open-weight step-2 runs."""
    return {
        "input": MODE,
        "include_reasoning": s["include_reasoning"],
        "include_subcategory": s["include_subcategory"],
        "shots": 0,
        "prompt_hash": short_hash(s["system_prompt"] + "\n\n" + USER_TEMPLATE),
        "codebook": s["codebook"].name,
        "codebook_hash": s["codebook"].hash,
        "mutable_prompt": str(s["mutable_path"]) if s["mutable_path"] else None,
        "mutable_hash": short_hash(s["mutable"]) if s["mutable"] else None,
        "description_run_id": desc_recs[0].get("run_id"),
        "description_model": desc_recs[0].get("model"),
        "loop_rule": loop_rule,        # None: descriptions are used as written
    }


def find_description_run(arg: str, cfg: dict) -> Path:
    p = Path(arg)
    if p.suffix == ".jsonl" and p.exists():
        return p
    hits = sorted(resolve(cfg["describe_video"]["output_dir"]).glob(f"*{arg}*.jsonl"))
    if len(hits) != 1:
        raise SystemExit(f"{'No' if not hits else 'Several'} description runs match {arg!r}"
                         + "".join(f"\n  {h}" for h in hits))
    return hits[0]


def apply_loop_rule(recs: list[dict]) -> int:
    """Collapse repeated blocks in every description (src.loops); the step-1 file is not
    changed. Adds description_degenerate / description_loop_start / description_chars_removed
    to each record. Returns the number of descriptions that were changed."""
    changed = 0
    for r in recs:
        clean, info = loops.collapse_repeats(r["description"])
        r["description_degenerate"] = info is not None
        r["description_loop_start"] = info["first_start"] if info else None
        r["description_chars_removed"] = info["chars_removed"] if info else 0
        if info:
            r["description"] = clean
            changed += 1
    return changed


def load_descriptions(arg: str, cfg: dict, ids: str | None, limit: int | None,
                      use_loop_rule: bool = True):
    import pandas as pd
    desc_file = find_description_run(arg, cfg)
    recs = [r for r in read_jsonl(desc_file) if r.get("description")]
    if not recs:
        raise SystemExit(f"No descriptions in {desc_file}")
    if use_loop_rule:
        apply_loop_rule(recs)
    df = pd.DataFrame(recs).drop_duplicates("vid", keep="last")
    return desc_file, recs, select_rows(df, ids, limit)


def _int_or_none(v):
    """pandas turns a missing integer into NaN; keep the record valid JSON."""
    return None if v is None or v != v else int(v)


def make_record(rec: dict, pred: dict, cfg: dict, extra: dict) -> dict:
    """Same fields as a single-step record; description run fields replace the video ones."""
    label_col = cfg["data"]["label_col"]
    return {
        "vid": rec["vid"],
        "video_id": rec.get("video_id"),
        "pred_label": pred["label"],
        "pred_subcategory": pred["subcategory"],
        "subcategory_consistent": pred["subcategory_consistent"],
        "reasoning": pred["reasoning"],
        "human_label": rec.get("human_label"),
        **{c: rec.get(c) for c in cfg["data"].get("extra_cols", []) if c != label_col},
        "description_missing_headings": rec.get("missing_headings"),
        "description_finish_reason": rec.get("finish_reason"),
        "description_degenerate": rec.get("description_degenerate"),
        "description_loop_start": _int_or_none(rec.get("description_loop_start")),
        "description_chars_removed": _int_or_none(rec.get("description_chars_removed")),
        **extra,
        "generated_at": now_iso(),
    }


def print_result(rec: dict, pred: dict, prefix: str = "") -> None:
    mark = "✓" if pred["label"] == rec.get("human_label") else "·"
    sub = (f" [{pred['subcategory']}{'' if pred['subcategory_consistent'] in (True, None) else ' - INCONSISTENT'}]"
           if pred["subcategory"] else "")
    print(f"{prefix}{mark} {rec['vid']}: {pred['label']}{sub}  (human: {rec.get('human_label')})",
          flush=True)


def summary(out_path: Path) -> None:
    recs = read_jsonl(out_path)
    if recs:
        acc = sum(r["pred_label"] == r["human_label"] for r in recs) / len(recs)
        print(f"Raw agreement with human labels so far: {acc:.1%} (n={len(recs)})")


def classify_one(rec, cfg, backend, s, schema, max_new, run_info, out_path, failed_log) -> bool:
    from src.classify_video import parse_response
    try:
        msg = user_message(rec.get(cfg["data"].get("desc_col", "desc")), rec["description"])
        reply = backend.generate(s["system_prompt"], msg, schema=schema, max_new_tokens=max_new)
        pred = parse_response(reply, s["codebook"], s["include_reasoning"], s["include_subcategory"])
    except Exception as e:
        print(f"FAIL {rec['vid']}: {str(e)[:300]}")
        log_failure(failed_log, rec["vid"], TASK, e)
        e = None
        backend.after_failure()
        return False
    append_jsonl(out_path, make_record(rec, pred, cfg, {
        "finish_reason": reply.finish_reason,
        "model_version": reply.model_version,
        **reply.usage, **reply.extra, **run_info}))
    print_result(rec, pred)
    return True


def main():
    from src.backends import make_backend
    from src.classify_video import json_schema
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--descriptions", required=True,
                    help="description run file (.jsonl) or its run_id, from src.describe_video")
    ap.add_argument("--backend", choices=("gemini", "omni", "text_lm"),
                    help="model backend (default: classify_text.backend in the config, else gemini)")
    ap.add_argument("--model-path", help="local model folder (omni, text_lm); overrides the config")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--ids", help="text file with one vid per line")
    ap.add_argument("--limit", type=int, help="only the first N videos (after --ids)")
    ap.add_argument("--keep-loops", action="store_true",
                    help="use the descriptions as written (no repetition rule, src.loops)")
    ap.add_argument("--dry-run", action="store_true", help="print prompt and run info; call no model")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg[TASK]
    backend = make_backend(args.backend or tcfg.get("backend", "gemini"), cfg, TASK, args.model_path)
    s = shared_setup(cfg)
    desc_file, desc_recs, df = load_descriptions(args.descriptions, cfg, args.ids, args.limit,
                                                 use_loop_rule=not args.keep_loops)
    schema = json_schema(s["codebook"], s["include_reasoning"], s["include_subcategory"])
    max_new = int(tcfg.get("max_new_tokens", 1024))   # local models only

    settings = {"task": TASK, **backend.settings(video=False, max_new_tokens=max_new),
                **shared_settings(s, desc_recs, None if args.keep_loops else loops.RULE)}
    run_id = short_hash(settings)
    run_info = {"run_id": run_id, **{k: v for k, v in settings.items() if k != "task"}}

    out_dir = resolve(tcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{s['codebook'].name}_{backend.name}_{run_id}"
    out_path = out_dir / f"{stem}.jsonl"
    failed_log = out_dir / f"{stem}_failed.log"
    done = {r["vid"] for r in read_jsonl(out_path) if r.get("pred_label")}
    todo = df[~df["vid"].isin(done)]

    print(f"Run {run_id}  ->  {out_path.relative_to(resolve('.'))}")
    print(f"Descriptions: {desc_file.name} ({len(desc_recs)} videos)")
    if args.keep_loops:
        print("Repetition rule: off (--keep-loops)")
    else:
        n_deg = int(df["description_degenerate"].sum())
        print(f"Repetition rule (src.loops): {n_deg} of {len(df)} selected descriptions "
              f"had repeated blocks removed ({int(df['description_chars_removed'].sum())} characters)")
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
                                         "system_prompt": s["system_prompt"],
                                         "user_message": USER_TEMPLATE,
                                         "codebook_path": str(s["codebook"].path),
                                         "description_file": str(desc_file)},
                                        indent=2, ensure_ascii=False), encoding="utf-8")

    backend.load()
    rows = todo.to_dict("records")
    ok = run_rows(rows, lambda r: classify_one(r, cfg, backend, s, schema, max_new, run_info,
                                               out_path, failed_log), backend.workers(tcfg))

    print(f"\nDone: {ok} classified, {len(rows) - ok} failed. Results: {out_path}")
    if len(rows) - ok:
        print(f"Failures logged to {failed_log}. Re-run the same command to retry them.")
    summary(out_path)


if __name__ == "__main__":
    main()
