"""Gemini API backend: client, generation config, video input, retries, token usage.

The output schema arrives as plain JSON Schema (src.classify_video.json_schema) and is
converted to the API's Schema type; the API enforces it during decoding (structured
output). `maxLength` and `additionalProperties` are dropped: the API does not need them
and the converted schema is then identical to the one earlier runs sent.
"""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path

from src.backends import Reply

RETRYABLE_SIGNALS = ["429", "RESOURCE_EXHAUSTED", "500", "INTERNAL", "503", "UNAVAILABLE",
                     "504", "DEADLINE_EXCEEDED", "high demand", "overloaded",
                     "timed out", "Timeout", "Connection"]


def thinking_settings(gcfg: dict) -> dict:
    """Normalized thinking settings, used both for the API call and for run metadata."""
    t = gcfg.get("thinking") or {}
    return {"level": t.get("level"), "budget": t.get("budget")}


def to_gemini_schema(schema: dict):
    """Plain JSON Schema (an object of string / enum-string properties) -> types.Schema,
    keys generated in the order of `required`."""
    from google.genai import types
    props = {}
    for key, p in schema["properties"].items():
        kw = {"type": types.Type.STRING}
        if "enum" in p:
            kw["enum"] = list(p["enum"])
        props[key] = types.Schema(**kw)
    order = list(schema["required"])
    return types.Schema(type=types.Type.OBJECT, properties=props, required=order,
                        property_ordering=order)


def build_generation_config(gcfg: dict, system_instruction: str, response_schema=None):
    from google.genai import types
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
def video_part(client, path: Path, inline_limit_mb: float = 18):
    """Yield a content part for a local video. Small files are sent inline; larger
    files are uploaded to the File API and deleted from the cloud afterwards."""
    from google.genai import types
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


def call_with_retries(client, model: str, contents, config, max_retries: int = 5):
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
    return {"prompt_tokens": u.prompt_token_count, "output_tokens": u.candidates_token_count,
            "thinking_tokens": u.thoughts_token_count, "total_tokens": u.total_token_count}


def finish_reason(resp) -> str | None:
    if resp.candidates:
        fr = resp.candidates[0].finish_reason
        return getattr(fr, "name", str(fr)) if fr is not None else None
    pf = getattr(resp, "prompt_feedback", None)
    return f"blocked: {pf.block_reason}" if pf and pf.block_reason else None


class GeminiBackend:
    local = False

    def __init__(self, cfg: dict, task: str):
        self.gcfg = cfg["gemini"]
        # A task section may set its own `model` (e.g. a different Gemini for step 1).
        self.name = cfg.get(task, {}).get("model") or self.gcfg["model"]
        self.client = None
        self._configs = {}

    def workers(self, task_cfg: dict) -> int:
        return int(task_cfg.get("workers", 4))

    def settings(self, video: bool, max_new_tokens: int | None = None,
                 schema: bool = True) -> dict:
        """Run-signature entries. media_resolution only matters when a video is sent.
        No output-length cap is set for Gemini, so max_new_tokens is not part of it."""
        s = {"model": self.name, "temperature": self.gcfg.get("temperature", 0.0),
             "seed": self.gcfg.get("seed"), "thinking": thinking_settings(self.gcfg)}
        if video:
            s["media_resolution"] = self.gcfg.get("media_resolution")
        return s

    def load(self, need_schema: bool = True):
        from google import genai
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise SystemExit('GEMINI_API_KEY is not set. Run: export GEMINI_API_KEY="..."')
        self.client = genai.Client(api_key=key)

    def _config(self, system_prompt: str, schema: dict | None):
        key = (system_prompt, repr(schema))
        if key not in self._configs:
            self._configs[key] = build_generation_config(
                self.gcfg, system_prompt, to_gemini_schema(schema) if schema else None)
        return self._configs[key]

    def generate(self, system_prompt: str, user_message: str, video: Path | None = None,
                 schema: dict | None = None, max_new_tokens: int | None = None) -> Reply:
        config = self._config(system_prompt, schema)
        retries = self.gcfg.get("max_retries", 5)
        if video is not None:
            with video_part(self.client, video, self.gcfg.get("inline_limit_mb", 18)) as vpart:
                resp = call_with_retries(self.client, self.name, [vpart, user_message], config, retries)
        else:
            resp = call_with_retries(self.client, self.name, [user_message], config, retries)
        fr = finish_reason(resp)
        text = (resp.text or "").strip()
        if not text:
            raise RuntimeError(f"empty response (finish_reason={fr})")
        return Reply(text=text, finish_reason=fr,
                     model_version=getattr(resp, "model_version", None), usage=usage(resp))

    def after_failure(self):
        pass
