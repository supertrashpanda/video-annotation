"""Sample a label-capped dataset and split it into train / dev / test.

Typical workflow: sample from the whole CSV first, then download only the sample.
    python -m src.make_splits                                   # writes data/splits/
    python -m src.download_videos --ids data/splits/all_ids.txt
    python -m src.make_splits --report                          # how many are usable

Procedure (all settings in the `splits` section of config.yaml):
  1. Candidates: all rows of the CSV (or only cached videos if `require_cached: true`).
  2. Cap: for each label, keep at most `max_per_label` videos. If a label has more,
     sample down proportionally to the `strata_col` subcategories (largest
     remainder rounding), so subcategory shares within the label are preserved.
  3. Split: within each label, assign videos to train / dev / test in proportion
     to `ratios`, stratified by subcategory. Small labels (fewer than
     `small_label.below` videos) keep only `small_label.train` videos in train;
     the rest is split dev:test by `ratios`.
  4. `force_train` vids (codebook example videos) are always kept and put in train.

Videos that later fail to download stay in the split files; downstream scripts
skip uncached videos. `--report` shows how many videos per split / label are
actually cached (attrition, to be reported in the paper) and saves it as
availability.csv.

Outputs in `output_dir`: train_ids.txt, dev_ids.txt, test_ids.txt, all_ids.txt,
splits.csv, split_summary.csv. Re-running with the same seed and data gives
identical splits. Existing split files are not overwritten unless --overwrite.

Usage (from the repository root):
    python -m src.make_splits --dry-run      # print the summary, write nothing
    python -m src.make_splits
    python -m src.make_splits --report       # after downloading
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.common import load_config, load_dataset, now_iso, resolve, unavailable_path, video_path

SPLITS = ["train", "dev", "test"]


def allocate(total: int, weights: dict[str, float]) -> dict[str, int]:
    """Split an integer total across keys in proportion to weights (largest remainder)."""
    keys = list(weights)
    w = np.array([weights[k] for k in keys], dtype=float)
    if total <= 0 or w.sum() == 0:
        return {k: 0 for k in keys}
    exact = total * w / w.sum()
    base = np.floor(exact).astype(int)
    for i in np.argsort(-(exact - base), kind="stable")[: total - base.sum()]:
        base[i] += 1
    return dict(zip(keys, base.tolist()))


def cap_label(group: pd.DataFrame, cap: int, strata_col: str, rng) -> pd.DataFrame:
    """Down-sample one label to `cap` rows, proportional to subcategory sizes.
    Forced rows are always kept and count toward their subcategory's quota."""
    if len(group) <= cap:
        return group
    sizes = group[strata_col].value_counts().to_dict()
    quotas = allocate(cap, sizes)
    kept = []
    for cat, g in group.groupby(strata_col, sort=True):
        forced, rest = g[g["_forced"]], g[~g["_forced"]]
        n_rest = max(quotas[cat] - len(forced), 0)
        kept.append(forced)
        kept.append(rest.sample(n=min(n_rest, len(rest)), random_state=rng))
    return pd.concat(kept)


def split_counts(n: int, n_forced: int, ratios: dict[str, float], small: dict | None) -> dict[str, int]:
    """Number of videos per split for one label.
    Labels with fewer than small["below"] videos keep only small["train"] in train
    (enough for codebook / few-shot examples); the rest is split dev:test by `ratios`."""
    if small and n < int(small["below"]):
        n_train = min(max(int(small["train"]), n_forced), n)
        rest = allocate(n - n_train, {"dev": ratios["dev"], "test": ratios["test"]})
        return {"train": n_train, **rest}
    counts = allocate(n, ratios)
    shortfall = n_forced - counts["train"]
    if shortfall > 0:  # more forced videos than the train quota: take them from test
        counts["train"] += shortfall
        counts["test"] -= shortfall
    return counts


def stratified_order(g: pd.DataFrame, strata_col: str, rng) -> list:
    """Random order of rows in which every prefix has roughly the label's
    subcategory proportions (systematic interleaving of shuffled strata)."""
    keys = []
    for _, sub in g.groupby(strata_col, sort=True):
        sub = sub.sample(frac=1, random_state=rng)
        pos = (np.arange(len(sub)) + rng.uniform()) / len(sub)
        keys.append(pd.Series(pos, index=sub.index))
    return pd.concat(keys).sort_values(kind="stable").index.tolist()


def split_label(g: pd.DataFrame, strata_col: str, ratios: dict[str, float],
                small: dict | None, rng) -> pd.Series:
    """Assign train/dev/test to all videos of one label, stratified by subcategory.
    Forced videos are put in train first."""
    forced = g.index[g["_forced"]].tolist()
    rest = stratified_order(g[~g["_forced"]], strata_col, rng)
    counts = split_counts(len(g), len(forced), ratios, small)
    names = (["train"] * counts["train"] + ["dev"] * counts["dev"] + ["test"] * counts["test"])
    return pd.Series(names, index=forced + rest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--dry-run", action="store_true", help="print the summary, write nothing")
    ap.add_argument("--report", action="store_true",
                    help="report how many videos in the existing splits are cached, then exit")
    ap.add_argument("--overwrite", action="store_true", help="replace existing split files")
    args = ap.parse_args()

    cfg = load_config(args.config)
    scfg = cfg["splits"]
    label_col, strata_col = cfg["data"]["label_col"], scfg.get("strata_col", "category")
    out_dir = resolve(scfg["output_dir"])

    if args.report:
        report(cfg, out_dir, label_col)
        return

    ratios = {k: float(scfg["ratios"][k]) for k in SPLITS}
    cap = int(scfg["max_per_label"])
    rng = np.random.RandomState(int(scfg["seed"]))
    require_cached = bool(scfg.get("require_cached", False))

    df = load_dataset(cfg)
    force = set(scfg.get("force_train") or [])
    df["_forced"] = df["vid"].isin(force)
    if require_cached:
        df["_cached"] = df["vid"].map(lambda v: video_path(cfg, v).exists())
        if not df["_cached"].any():
            raise SystemExit("No cached videos found. Run `python -m src.download_videos` first.")
        pool = df[df["_cached"]]
    else:
        pool = df

    missing_forced = force - set(pool["vid"])
    if missing_forced:
        print(f"Warning: force_train vids not in the candidate pool, skipped: {sorted(missing_forced)}\n")

    sampled = pd.concat([cap_label(g, cap, strata_col, rng)
                         for _, g in pool.groupby(label_col, sort=True)])
    small = scfg.get("small_label")
    sampled["split"] = pd.concat([split_label(g, strata_col, ratios, small, rng)
                                  for _, g in sampled.groupby(label_col, sort=True)])

    summary = (sampled.groupby([label_col, strata_col, "split"]).size()
                      .unstack("split", fill_value=0).reindex(columns=SPLITS, fill_value=0))
    summary["total"] = summary.sum(axis=1)
    print("Split sizes by label / subcategory:")
    print(summary.to_string(), "\n")
    print("Split sizes by label:")
    print(summary.groupby(level=0).sum().to_string())
    print(f"\nTotal: {len(sampled)}  " + "  ".join(f"{s}={int((sampled.split == s).sum())}" for s in SPLITS))

    if args.dry_run:
        return
    if (out_dir / "splits.csv").exists() and not args.overwrite:
        raise SystemExit(f"\n{out_dir / 'splits.csv'} already exists. Splits should stay fixed once "
                         f"experiments start; pass --overwrite to replace them.")

    out_dir.mkdir(parents=True, exist_ok=True)
    keep_cols = [c for c in ["vid", "video_id", label_col, strata_col, "split"] if c in sampled.columns]
    sampled["split"] = pd.Categorical(sampled["split"], categories=SPLITS, ordered=True)
    sampled = sampled.sort_values(["split", label_col, strata_col, "vid"])
    sampled[keep_cols].to_csv(out_dir / "splits.csv", index=False)
    for s in SPLITS:
        ids = sampled.loc[sampled.split == s, "vid"].tolist()
        (out_dir / f"{s}_ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    (out_dir / "all_ids.txt").write_text("\n".join(sampled["vid"]) + "\n", encoding="utf-8")
    summary.reset_index().to_csv(out_dir / "split_summary.csv", index=False)
    (out_dir / "split_config.json").write_text(json.dumps(
        {**{k: v for k, v in scfg.items() if k != "output_dir"}, "created_at": now_iso(),
         "n_candidates": int(len(pool)), "n_sampled": int(len(sampled))},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote splits to {out_dir}")
    print(f"Next: python -m src.download_videos --ids {scfg['output_dir']}/all_ids.txt")


def report(cfg: dict, out_dir, label_col: str) -> None:
    """Count cached (usable) videos per split and label in the existing split files.
    `removed` counts videos for which the server returned its placeholder file
    (moved to data/videos/_unavailable/); they are not usable."""
    path = out_dir / "splits.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run `python -m src.make_splits` first.")
    s = pd.read_csv(path, dtype=str)
    s["cached"] = s["vid"].map(lambda v: video_path(cfg, v).exists())
    s["removed"] = s["vid"].map(lambda v: unavailable_path(cfg, v).exists()) & ~s["cached"]
    tab = (s.groupby(["split", label_col])
             .agg(sampled=("cached", "size"), cached=("cached", "sum"), removed=("removed", "sum"))
             .reindex(SPLITS, level=0))
    tab["cached_pct"] = (100 * tab["cached"] / tab["sampled"]).round(1)
    print("Usable (cached) videos by split / label:")
    print(tab.to_string())
    tot = (s.groupby("split").agg(sampled=("cached", "size"), cached=("cached", "sum"),
                                  removed=("removed", "sum")).reindex(SPLITS))
    print("\nBy split:")
    print(tot.to_string())
    tab.reset_index().to_csv(out_dir / "availability.csv", index=False)
    print(f"\nSaved to {out_dir / 'availability.csv'}")


if __name__ == "__main__":
    main()
