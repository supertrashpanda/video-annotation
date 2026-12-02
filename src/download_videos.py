"""Download videos listed in the dataset CSV into a local cache (data/videos/{vid}.mp4).

Already-downloaded files are skipped, so the script can be re-run to retry failures.

Usage (from the repository root):
    python -m src.download_videos                    # all videos
    python -m src.download_videos --limit 20         # first 20 rows
    python -m src.download_videos --ids my_ids.txt   # vids listed one per line
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import parse_qs, urlencode, urlsplit, urlunsplit

import requests

from src.common import load_config, load_dataset, log_failure, resolve, select_rows, video_path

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


def download_one(url: str, dest, ratio: str | None, max_mb: float) -> tuple[str, float]:
    """Try each candidate URL; write atomically to `dest`. Returns (url_used, size_mb)."""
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
                os.replace(tmp, dest)
                return u, size / 1024 / 1024
            except ValueError:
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
    args = ap.parse_args()

    cfg = load_config(args.config)
    dcfg = cfg["download"]
    video_dir = resolve(cfg["data"]["video_dir"])
    video_dir.mkdir(parents=True, exist_ok=True)
    failed_log = video_dir / "_download_failed.log"

    df = select_rows(load_dataset(cfg), args.ids, args.limit)
    todo = [r for r in df.to_dict("records") if not video_path(cfg, r["vid"]).exists()]
    print(f"{len(df)} videos selected, {len(df) - len(todo)} already cached, {len(todo)} to download\n")

    ok = 0
    with ThreadPoolExecutor(max_workers=dcfg.get("workers", 4)) as pool:
        futs = {pool.submit(download_one, r["video_url"], video_path(cfg, r["vid"]),
                            dcfg.get("ratio"), dcfg.get("max_video_mb", 500)): r["vid"] for r in todo}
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


if __name__ == "__main__":
    main()
