"""Shared helpers: config loading, dataset loading, hashing, JSONL I/O."""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
_write_lock = threading.Lock()


def load_config(path: str | Path = "config.yaml") -> dict:
    with open(resolve(path), encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(path: str | Path) -> Path:
    """Resolve a path relative to the repository root (absolute paths pass through)."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else REPO_ROOT / p


def short_hash(obj) -> str:
    """Stable 8-character hash of a string or JSON-serializable object."""
    s = obj if isinstance(obj, str) else json.dumps(obj, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:8]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def vid_from_url(url) -> str | None:
    """Extract the Douyin video file id (e.g. v0300fg10000...) from a play URL."""
    if not isinstance(url, str):
        return None
    return (parse_qs(urlsplit(url).query).get("video_id") or [None])[0]


def load_dataset(cfg: dict) -> pd.DataFrame:
    """Load the CSV as strings (never let IDs become floats) and add a `vid` key column."""
    df = pd.read_csv(resolve(cfg["data"]["csv"]), dtype=str, keep_default_na=False)
    if "video_url" not in df.columns:
        raise SystemExit(f"CSV has no `video_url` column; columns are {list(df.columns)}")
    df["vid"] = df["video_url"].map(vid_from_url)
    n_bad = (df["vid"].isna() | (df["vid"] == "")).sum()
    if n_bad:
        print(f"Warning: {n_bad} rows without a parsable vid were dropped.")
    df = df[df["vid"].notna() & (df["vid"] != "")]
    n_dup = df["vid"].duplicated().sum()
    if n_dup:
        print(f"Warning: {n_dup} duplicate vids were dropped (first occurrence kept).")
    return df.drop_duplicates("vid").reset_index(drop=True)


def select_rows(df: pd.DataFrame, ids_file: str | None, limit: int | None) -> pd.DataFrame:
    """Optionally restrict to vids listed in a file (one per line), then take the first N."""
    if ids_file:
        wanted = [l.strip() for l in open(resolve(ids_file), encoding="utf-8") if l.strip()]
        missing = set(wanted) - set(df["vid"])
        if missing:
            print(f"Warning: {len(missing)} vids in {ids_file} are not in the dataset.")
        df = df[df["vid"].isin(wanted)]
    if limit:
        df = df.head(limit)
    return df


def video_path(cfg: dict, vid: str) -> Path:
    return resolve(cfg["data"]["video_dir"]) / f"{vid}.mp4"


def append_jsonl(path: Path, record: dict) -> None:
    """Thread-safe append of one JSON record."""
    with _write_lock, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a half-written line from an interrupted run
    return out


def log_failure(path: Path, vid: str, stage: str, err) -> None:
    msg = str(err).replace("\n", " ")[:500]
    with _write_lock, open(path, "a", encoding="utf-8") as f:
        f.write(f"{now_iso()}\t{vid}\t{stage}\t{msg}\n")
