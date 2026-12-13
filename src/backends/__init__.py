"""Model backends. Every task script (classify_video, describe_video, classify_text)
talks to a model only through this interface, so the same task code runs with Gemini or
with a local open-weight model:

    backend = make_backend("gemini" | "omni" | "text_lm", cfg, task)
    backend.settings(video=...)     # entries for the run signature (model, decoding, ...)
    backend.load()                  # client / model weights; skipped by --dry-run
    reply = backend.generate(system_prompt, user_message, video=path_or_None,
                             schema=json_schema_or_None, max_new_tokens=...)

    gemini   Gemini API: video, audio and text input; schema enforced by the API.
    omni     Qwen2.5-Omni, local (transformers): video + audio track, or text only.
    text_lm  a local text-only language model (e.g. Qwen3-8B), transformers.

Local backends enforce the schema with constrained decoding (src.constrained) when
`constrained_decoding` is on. Heavy libraries (google-genai, torch, transformers) are
imported only by the backend that needs them, so dry runs need none of them.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

BACKENDS = ("gemini", "omni", "text_lm")


@dataclass
class Reply:
    text: str
    finish_reason: str | None = None
    model_version: str | None = None
    usage: dict = field(default_factory=dict)   # prompt/output/thinking/total tokens
    extra: dict = field(default_factory=dict)   # backend-specific fields for the record


def make_backend(name: str, cfg: dict, task: str, model_path: str | None = None):
    """`task` is the config section of the calling script; a Gemini task section may set
    its own `model`. `model_path` overrides the local model folder from the config."""
    if name == "gemini":
        from src.backends.gemini import GeminiBackend
        return GeminiBackend(cfg, task)
    if name == "omni":
        from src.backends.omni import OmniBackend
        return OmniBackend(cfg, model_path)
    if name == "text_lm":
        from src.backends.text_lm import TextLMBackend
        return TextLMBackend(cfg, model_path)
    raise SystemExit(f"Unknown backend {name!r}; expected one of {BACKENDS}")


def extract_json(text: str) -> dict:
    """Last JSON object in `text`. Tolerates ```json fences and prose around the object,
    and raw control characters inside strings (strict=False), which local models
    sometimes emit. A clean Gemini reply parses to the same object as json.loads."""
    cleaned = re.sub(r"```(?:json)?", "", text or "")
    dec, found, i = json.JSONDecoder(strict=False), [], 0
    while True:
        i = cleaned.find("{", i)
        if i < 0:
            break
        try:
            obj, end = dec.raw_decode(cleaned, i)
            if isinstance(obj, dict):
                found.append(obj)
            i = end
        except json.JSONDecodeError:
            i += 1
    if not found:
        raise json.JSONDecodeError("no JSON object in reply", text or "", 0)
    return found[-1]


def free_gpu_memory() -> None:
    """Release GPU memory still held by a failed call (an exception keeps its tensors
    alive until it has been handled, so the cache cannot be emptied inside generate)."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
