"""Shared helpers: config loading, dataset loading, hashing, JSONL I/O."""
from __future__ import annotations

import hashlib
import io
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


def read_text_robust(path: Path, encoding: str = "utf-8") -> str:
    """Decode a text file. If a few bytes are not valid in `encoding` (e.g. a Chinese
    character or emoji cut in half by an earlier tool), replace them with U+FFFD and
    report the affected lines instead of crashing. Stops if the damage is widespread,
    which usually means the file is in a different encoding (e.g. gb18030)."""
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8-sig" if encoding.lower() in ("utf-8", "utf8") else encoding)
    except UnicodeDecodeError:
        pass
    text = raw.decode(encoding, errors="replace")
    bad_lines = [i for i, line in enumerate(text.splitlines(), 1) if "�" in line]
    n_lines = text.count("\n") + 1
    if len(bad_lines) > max(20, 0.01 * n_lines):
        raise SystemExit(
            f"{path} has invalid {encoding} bytes on {len(bad_lines)} lines; it is probably "
            f"saved in another encoding. Set `data.encoding` in config.yaml (e.g. gb18030) "
            f"or re-export the file as UTF-8.")
    print(f"Warning: {path.name} has invalid {encoding} bytes on {len(bad_lines)} line(s) "
          f"{bad_lines[:10]}; they were replaced with '�'. Only free-text columns "
          f"should be affected - check these rows.")
    return text


def load_dataset(cfg: dict) -> pd.DataFrame:
    """Load the CSV as strings (never let IDs become floats) and add a `vid` key column."""
    path = resolve(cfg["data"]["csv"])
    text = read_text_robust(path, cfg["data"].get("encoding", "utf-8"))
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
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


UNAVAILABLE_DIR = "_unavailable"   # subfolder of video_dir for placeholder files


def unavailable_path(cfg: dict, vid: str) -> Path:
    """Where a placeholder (deleted-video) file is kept after `--check-cache`."""
    return resolve(cfg["data"]["video_dir"]) / UNAVAILABLE_DIR / f"{vid}.mp4"


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def placeholder_hashes(cfg: dict) -> set:
    return {h.lower() for h in (cfg.get("download", {}).get("placeholder_md5") or [])}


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
    msg = str(err).replace("\n", " ")[:3000]
    with _write_lock, open(path, "a", encoding="utf-8") as f:
        f.write(f"{now_iso()}\t{vid}\t{stage}\t{msg}\n")


def run_rows(rows: list, fn, workers: int = 1, every: int = 50) -> int:
    """Call fn(row) for every row (in parallel threads if workers > 1; one at a time for
    a local model) and return how many returned True."""
    ok = 0
    if workers <= 1:
        for i, r in enumerate(rows, 1):
            ok += bool(fn(r))
            if i % every == 0:
                print(f"── progress {i}/{len(rows)}, {ok} ok", flush=True)
        return ok
    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(fn, r) for r in rows]
        for i, f in enumerate(as_completed(futs), 1):
            ok += bool(f.result())
            if i % every == 0:
                print(f"── progress {i}/{len(rows)}, {ok} ok", flush=True)
    return ok
