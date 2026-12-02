"""Gemini helpers: client, generation config, video input, retries, token usage."""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path

from google import genai
from google.genai import types

RETRYABLE_SIGNALS = ["429", "RESOURCE_EXHAUSTED", "500", "INTERNAL", "503", "UNAVAILABLE",
                     "504", "DEADLINE_EXCEEDED", "high demand", "overloaded",
                     "timed out", "Timeout", "Connection"]


def make_client() -> genai.Client:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit('GEMINI_API_KEY is not set. Run: export GEMINI_API_KEY="..."')
    return genai.Client(api_key=key)


def thinking_settings(gcfg: dict) -> dict:
    """Normalized thinking settings, used both for the API call and for run metadata."""
    t = gcfg.get("thinking") or {}
    return {"level": t.get("level"), "budget": t.get("budget")}


def build_generation_config(gcfg: dict, system_instruction: str,
                            response_schema: types.Schema | None = None) -> types.GenerateContentConfig:
    kwargs = dict(system_instruction=system_instruction, temperature=gcfg.get("temperature", 0.0))
    if gcfg.get("seed") is not None:
        kwargs["seed"] = int(gcfg["seed"])
    t = thinking_settings(gcfg)
    if t["level"] is not None or t["budget"] is not None:
        tk = {}
        if t["level"] is not None:
            tk["thinking_level"] = t["level"]
        if t["budget"] is not None:
            tk["thinking_budget"] = int(t["budget"])
        kwargs["thinking_config"] = types.ThinkingConfig(**tk)
    if gcfg.get("media_resolution"):
        kwargs["media_resolution"] = gcfg["media_resolution"]
    if response_schema is not None:
        kwargs["response_mime_type"] = "application/json"
        kwargs["response_schema"] = response_schema
    return types.GenerateContentConfig(**kwargs)


@contextmanager
def video_part(client: genai.Client, path: Path, inline_limit_mb: float = 18):
    """Yield a content part for a local video. Small files are sent inline; larger
    files are uploaded to the File API and deleted from the cloud afterwards."""
    size_mb = path.stat().st_size / 1024 / 1024
    if size_mb <= inline_limit_mb:
        yield types.Part.from_bytes(data=path.read_bytes(), mime_type="video/mp4")
        return
    uploaded = client.files.upload(file=str(path))
    try:
        deadline = time.time() + 600
        while uploaded.state.name == "PROCESSING":
            if time.time() > deadline:
                raise RuntimeError("File API processing timed out")
            time.sleep(3)
            uploaded = client.files.get(name=uploaded.name)
        if uploaded.state.name == "FAILED":
            raise RuntimeError("File API processing failed")
        yield uploaded
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception:
            pass


def is_retryable(e: Exception) -> bool:
    msg = str(e)
    return any(s in msg for s in RETRYABLE_SIGNALS)


def generate(client: genai.Client, model: str, contents, config: types.GenerateContentConfig,
             max_retries: int = 5):
    """generate_content with exponential backoff on transient errors."""
    for attempt in range(1, max_retries + 1):
        try:
            return client.models.generate_content(model=model, contents=contents, config=config)
        except Exception as e:
            if not is_retryable(e) or attempt == max_retries:
                raise
            wait = min(15 * 2 ** (attempt - 1), 240)
            print(f"  transient error (attempt {attempt}/{max_retries}), retrying in {wait}s: {str(e)[:150]}")
            time.sleep(wait)


def usage(resp) -> dict:
    u = getattr(resp, "usage_metadata", None)
    if u is None:
        return {}
    return {
        "prompt_tokens": u.prompt_token_count,
        "output_tokens": u.candidates_token_count,
        "thinking_tokens": u.thoughts_token_count,
        "total_tokens": u.total_token_count,
    }


def finish_reason(resp) -> str | None:
    if resp.candidates:
        fr = resp.candidates[0].finish_reason
        return getattr(fr, "name", str(fr)) if fr is not None else None
    pf = getattr(resp, "prompt_feedback", None)
    return f"blocked: {pf.block_reason}" if pf and pf.block_reason else None
