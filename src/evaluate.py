"""Evaluate a classification run against the human labels.

Reads one run file written by src.classify_video or src.classify_text (a .jsonl in
outputs/classify_video/ or outputs/classify_text/)
and reports, for the videos in it:
  - accuracy
  - precision / recall / F1 per label, and macro-F1
  - Krippendorff's alpha (nominal) between model and human labels
  - the confusion matrix (rows = human label, columns = model label)
  - how often the predicted subcategory belongs to the predicted label
  - token usage

Macro-F1 averages F1 over the labels that occur in the human labels of the evaluated
videos; labels with no human examples are listed and left out of the average.
Videos whose file is a deleted-video placeholder (moved to data/videos/_unavailable/)
are excluded.

Usage (from the repository root):
    python -m src.evaluate outputs/classify_video/<run file>.jsonl
    python -m src.evaluate f8083d9f                               # run_id is enough
    python -m src.evaluate f8083d9f --ids data/splits/pilot50_ids.txt

Results are printed and written to outputs/evaluate/:
    <run>[__<ids>]_metrics.json, _confusion.csv, _errors.csv
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from src.codebook import load_codebook
from src.common import load_config, now_iso, read_jsonl, resolve, unavailable_path

TOKEN_COLS = ["prompt_tokens", "output_tokens", "thinking_tokens", "total_tokens"]


# ───────────────────────── input ─────────────────────────
def find_run_file(run: str) -> Path:
    """Accept a path to a .jsonl file, or a run_id to look up under outputs/."""
    p = Path(run)
    if p.suffix == ".jsonl" and p.exists():
        return p
    hits = sorted(f for f in resolve("outputs").glob(f"*/*{run}*.jsonl"))
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise SystemExit(f"No run file found for {run!r}")
    raise SystemExit(f"{run!r} matches several files; pass the path:\n  " +
                     "\n  ".join(str(h) for h in hits))


def label_order(run_file: Path, cfg: dict) -> list[str] | None:
    """Labels in codebook order, from the run's .meta.json, else from config.yaml."""
    meta = run_file.with_suffix(".meta.json")
    path = None
    if meta.exists():
        path = json.loads(meta.read_text(encoding="utf-8")).get("codebook_path")
    # The run may have been made on another machine (e.g. ROAR), where the absolute
    # codebook path does not exist here; fall back to the codebook in config.yaml.
    for p in (path, cfg.get("classify_video", {}).get("codebook")):
        try:
            if p:
                return load_codebook(p).label_names
        except Exception:
            continue
    return None


def load_run(run_file: Path, cfg: dict, ids_file: str | None) -> pd.DataFrame:
    recs = [r for r in read_jsonl(run_file) if r.get("pred_label")]
    if not recs:
        raise SystemExit(f"No finished records in {run_file}")
    df = pd.DataFrame(recs).drop_duplicates("vid", keep="last")

    if ids_file:
        ids = [l.strip() for l in open(resolve(ids_file), encoding="utf-8") if l.strip()]
        missing = sorted(set(ids) - set(df.vid))
        df = df[df.vid.isin(ids)]
        if missing:
            print(f"Note: {len(missing)} of {len(ids)} ids have no result in this run "
                  f"(not run yet, failed, or video not cached).")

    removed = df.vid.map(lambda v: unavailable_path(cfg, v).exists())
    if removed.any():
        print(f"Note: excluding {int(removed.sum())} video(s) found in _unavailable/ (deleted on Douyin).")
        df = df[~removed]
    return df.reset_index(drop=True)


# ───────────────────────── metrics ─────────────────────────
def per_label_scores(human: pd.Series, pred: pd.Series, labels: list[str]) -> pd.DataFrame:
    rows = []
    for c in labels:
        tp = int(((pred == c) & (human == c)).sum())
        n_pred, n_true = int((pred == c).sum()), int((human == c).sum())
        p = tp / n_pred if n_pred else 0.0
        r = tp / n_true if n_true else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        rows.append({"label": c, "n_human": n_true, "n_pred": n_pred,
                     "precision": p, "recall": r, "f1": f1})
    return pd.DataFrame(rows)


def krippendorff_alpha_nominal(a: pd.Series, b: pd.Series) -> float:
    """Krippendorff's alpha, nominal data, two coders, no missing values."""
    pairs = list(zip(a, b))
    n = 2 * len(pairs)                      # number of pairable values
    if n < 2:
        return float("nan")
    totals = Counter(list(a) + list(b))     # n_c
    observed = sum(1 for x, y in pairs if x != y) * 2 / n           # D_o
    expected = (n * n - sum(v * v for v in totals.values())) / (n * (n - 1))  # D_e
    return 1.0 - observed / expected if expected else float("nan")


def evaluate(df: pd.DataFrame, labels: list[str]) -> dict:
    human, pred = df.human_label, df.pred_label
    scores = per_label_scores(human, pred, labels)
    present = scores[scores.n_human > 0]
    absent = scores.loc[scores.n_human == 0, "label"].tolist()

    result = {
        "n": int(len(df)),
        "accuracy": float((human == pred).mean()),
        "macro_f1": float(present.f1.mean()) if len(present) else float("nan"),
        "macro_f1_labels": present.label.tolist(),
        "labels_without_human_examples": absent,
        "krippendorff_alpha": krippendorff_alpha_nominal(human, pred),  # nan if undefined
        "per_label": scores.round(4).to_dict("records"),
    }
    if "subcategory_consistent" in df:
        sc = df.subcategory_consistent.dropna()
        result["subcategory_consistent"] = float(sc.astype(bool).mean()) if len(sc) else None
    tok = [c for c in TOKEN_COLS if c in df]
    if tok:
        t = df[tok].apply(pd.to_numeric, errors="coerce")
        result["tokens_mean"] = {k: (None if pd.isna(v) else v) for k, v in t.mean().round(1).items()}
        result["tokens_total"] = {k: int(v) for k, v in t.sum().items()}
    return result


# ───────────────────────── main ─────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run file (.jsonl) or run_id")
    ap.add_argument("--ids", help="text file with one vid per line; evaluate only these")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out-dir", default="outputs/evaluate")
    args = ap.parse_args()

    cfg = load_config(args.config)
    run_file = find_run_file(args.run)
    df = load_run(run_file, cfg, args.ids)
    if df.empty:
        raise SystemExit("Nothing to evaluate.")

    labels = label_order(run_file, cfg) or []
    extra = sorted((set(df.human_label) | set(df.pred_label)) - set(labels))
    # classify_text marks videos with no or several categories as "none" / "multiple";
    # they stay in the denominator and count as errors.
    special = [x for x in ("none", "multiple") if x in extra]
    if special:
        print(f"Note: {', '.join(f'{x}: {int((df.pred_label == x).sum())}' for x in special)} "
              f"(classify_text: no / several categories marked 1; counted as errors)")
    if set(extra) - set(special):
        print(f"Warning: labels not in the codebook: {extra}")
    labels = labels + extra

    res = evaluate(df, labels)
    res.update({"run_file": str(run_file), "ids_file": args.ids, "evaluated_at": now_iso()})

    # ---- print ----
    print(f"\nRun: {run_file.name}" + (f"   ids: {args.ids}" if args.ids else ""))
    print(f"n = {res['n']}")
    print(f"accuracy            {res['accuracy']:.3f}")
    print(f"macro-F1            {res['macro_f1']:.3f}   (over {len(res['macro_f1_labels'])} labels)")
    print(f"Krippendorff alpha  {res['krippendorff_alpha']:.3f}")
    if res.get("subcategory_consistent") is not None:
        print(f"subcategory consistent with label: {res['subcategory_consistent']:.3f}")
    if res["labels_without_human_examples"]:
        print(f"Note: no human examples of {res['labels_without_human_examples']}; "
              f"left out of macro-F1.")

    per = pd.DataFrame(res["per_label"]).set_index("label")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("\n" + per.round(3).to_string())
        cm = pd.crosstab(df.human_label, df.pred_label).reindex(index=labels, columns=labels, fill_value=0)
        cm.index.name, cm.columns.name = "human \\ model", None
        print("\n" + cm.to_string())
    if "tokens_mean" in res:
        print("\ntokens per video (mean):", res["tokens_mean"])

    errors = df[df.human_label != df.pred_label]
    cols = [c for c in ["vid", "human_label", "pred_label", "pred_subcategory", "category",
                        "desc", "reasoning"] if c in df]
    errors = errors[cols].sort_values(["human_label", "pred_label"])
    print(f"\n{len(errors)} errors (full list in the _errors.csv file)")

    # ---- write ----
    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = run_file.stem + (f"__{Path(args.ids).stem}" if args.ids else "")
    (out_dir / f"{stem}_metrics.json").write_text(json.dumps(res, indent=2, ensure_ascii=False),
                                                 encoding="utf-8")
    cm.to_csv(out_dir / f"{stem}_confusion.csv", encoding="utf-8-sig")
    errors.to_csv(out_dir / f"{stem}_errors.csv", index=False, encoding="utf-8-sig")
    print(f"Wrote {out_dir.relative_to(resolve('.'))}/{stem}_{{metrics.json,confusion.csv,errors.csv}}")


if __name__ == "__main__":
    main()
