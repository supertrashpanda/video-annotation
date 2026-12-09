"""Download videos listed in the dataset CSV into a local cache (data/videos/{vid}.mp4).

Already-downloaded files are skipped, so the script can be re-run to retry failures.

Deleted videos: Douyin may answer with a valid mp4 that only shows "video not available".
Files whose md5 is listed in `download.placeholder_md5` (config.yaml) are not cached as
videos: they are moved to data/videos/_unavailable/ and logged as failures, and later
runs skip them (unless --retry-unavailable).

Usage (from the repository root):
    python -m src.download_videos                    # all videos
    python -m src.download_videos --limit 20         # first 20 rows
    python -m src.download_videos --ids my_ids.txt   # vids listed one per line
    python -m src.download_videos --check-cache      # move cached placeholder files
                                                     # to data/videos/_unavailable/
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

import requests

from src.common import (UNAVAILABLE_DIR, file_md5, load_config, load_dataset, log_failure,
                        placeholder_hashes, resolve, select_rows, unavailable_path, video_path)


class VideoRemoved(Exception):
    """The server returned its placeholder file for a deleted video."""

PLAY_HOST = "aweme.snssdk.com"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 16_0 like Mac OS X)",
    "Referer": "https://www.douyin.com/",
}


def build_play_url(url: str, ratio: str | None) -> str:
    """Normalize to the aweme.snssdk.com play endpoint, no watermark, optional resolution."""
    parts = urlsplit(url)
    qs = {k: v[0] for k, v in parse_qs(parts.query).items()}
    qs["watermark"] = "0"
    if ratio:
        qs["ratio"] = ratio
    return urlunsplit(("https", PLAY_HOST, "/aweme/v1/play/", urlencode(qs), ""))


def candidate_urls(url: str, ratio: str | None) -> list[str]:
    out = []
    for u in (build_play_url(url, ratio), build_play_url(url, None), url):
        if u not in out:
            out.append(u)
    return out


def download_one(url: str, dest, ratio: str | None, max_mb: float,
                 placeholders: set = frozenset(), unavailable_dest=None) -> tuple[str, float]:
    """Try each candidate URL; write atomically to `dest`. Returns (url_used, size_mb).
    A file matching a known placeholder md5 is moved to `unavailable_dest` and
    raises VideoRemoved (every URL variant serves the same placeholder)."""
    tmp = dest.with_suffix(".part")
    last_err = None
    for u in candidate_urls(url, ratio):
        for attempt in range(2):
            try:
                with requests.get(u, headers=HEADERS, stream=True, timeout=60) as r:
                    ctype = r.headers.get("Content-Type", "")
                    if r.status_code != 200 or ("video" not in ctype and "octet-stream" not in ctype):
                        last_err = f"HTTP {r.status_code} / {ctype or 'no content-type'}"
                        break  # try the next URL
                    size = 0
                    with open(tmp, "wb") as f:
                        for chunk in r.iter_content(1 << 16):
                            f.write(chunk)
                            size += len(chunk)
                            if size > max_mb * 1024 * 1024:
                                raise ValueError(f"video larger than {max_mb} MB")
                if size < 10_000:
                    last_err = f"file too small ({size} bytes)"
                    break
                if placeholders and file_md5(tmp) in placeholders:
                    if unavailable_dest is not None:
                        unavailable_dest.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(tmp, unavailable_dest)
                    raise VideoRemoved("video removed (server returned the placeholder file)")
                os.replace(tmp, dest)
                return u, size / 1024 / 1024
            except (ValueError, VideoRemoved):
                tmp.unlink(missing_ok=True)
                raise
            except Exception as e:  # network hiccup: retry the same URL once
                last_err = e
                time.sleep(3)
            finally:
                if tmp.exists() and not dest.exists():
                    tmp.unlink(missing_ok=True)
    raise RuntimeError(f"all URLs failed; last error: {last_err}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--ids", help="text file with one vid per line")
    ap.add_argument("--limit", type=int, help="only the first N rows (after --ids)")
    ap.add_argument("--check-cache", action="store_true",
                    help="move cached files that match a placeholder md5 to "
                         f"data/videos/{UNAVAILABLE_DIR}/, then exit")
    ap.add_argument("--retry-unavailable", action="store_true",
                    help="also try again videos previously found to be removed")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dcfg = cfg["download"]
    video_dir = resolve(cfg["data"]["video_dir"])
    video_dir.mkdir(parents=True, exist_ok=True)
    failed_log = video_dir / "_download_failed.log"

    placeholders = placeholder_hashes(cfg)
    if args.check_cache:
        check_cache(cfg, video_dir, placeholders)
        return

    df = select_rows(load_dataset(cfg), args.ids, args.limit)
    rows = df.to_dict("records")
    cached = [r for r in rows if video_path(cfg, r["vid"]).exists()]
    removed = [r for r in rows if not video_path(cfg, r["vid"]).exists()
               and unavailable_path(cfg, r["vid"]).exists()]
    todo = [r for r in rows if not video_path(cfg, r["vid"]).exists()
            and (args.retry_unavailable or not unavailable_path(cfg, r["vid"]).exists())]
    print(f"{len(df)} videos selected, {len(cached)} already cached, "
          f"{len(removed)} known removed{' (retrying)' if args.retry_unavailable else ' (skipped)'}, "
          f"{len(todo)} to download\n")

    ok = 0
    with ThreadPoolExecutor(max_workers=dcfg.get("workers", 4)) as pool:
        futs = {pool.submit(download_one, r["video_url"], video_path(cfg, r["vid"]),
                            dcfg.get("ratio"), dcfg.get("max_video_mb", 500), placeholders,
                            unavailable_path(cfg, r["vid"])): r["vid"] for r in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            vid = futs[fut]
            try:
                _, mb = fut.result()
                ok += 1
                print(f"[{i}/{len(todo)}] ok   {vid} ({mb:.1f} MB)")
            except Exception as e:
                print(f"[{i}/{len(todo)}] FAIL {vid}: {e}")
                log_failure(failed_log, vid, "download", e)

    print(f"\nDone: {ok} downloaded, {len(todo) - ok} failed.")
    if len(todo) - ok:
        print(f"Failures logged to {failed_log}. Re-run to retry.")


def check_cache(cfg: dict, video_dir, placeholders: set) -> None:
    """Move cached files whose md5 matches a placeholder to the _unavailable subfolder."""
    if not placeholders:
        raise SystemExit("No download.placeholder_md5 in config.yaml; nothing to check.")
    files = sorted(video_dir.glob("*.mp4"))
    print(f"Checking {len(files)} cached files against {len(placeholders)} placeholder md5(s)...")
    moved = []
    for f in files:
        if file_md5(f) in placeholders:
            dest = unavailable_path(cfg, f.stem)
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(f, dest)
            moved.append(f.stem)
    print(f"Moved {len(moved)} placeholder files to {video_dir / UNAVAILABLE_DIR}")
    for v in moved:
        print("  ", v)


if __name__ == "__main__":
    main()
