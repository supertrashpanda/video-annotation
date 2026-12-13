"""Local open-weight backend: Qwen2.5-Omni (Hugging Face transformers), text output only.

Mirrors what gemini_utils does for Gemini: load the model once, then turn
(video file, system prompt, user message) into a response with `.text`, token usage
and a finish reason. torch / transformers are imported lazily so that dry runs and
the Gemini backend work on machines without a GPU stack.

Needs (in the Roar environment): torch, transformers (version that provides
Qwen2_5OmniForConditionalGeneration), qwen-omni-utils, accelerate, ffmpeg-readable mp4s.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field


@dataclass
class OmniResponse:
    text: str
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason_name: str | None = None
    model_version: str | None = None
    extra: dict = field(default_factory=dict)

    def usage(self) -> dict:
        return {"prompt_tokens": self.prompt_tokens, "output_tokens": self.output_tokens,
                "thinking_tokens": None,
                "total_tokens": (self.prompt_tokens or 0) + (self.output_tokens or 0)}


def extract_json(text: str) -> dict:
    """Last JSON object in `text` (tolerates ```json fences and prose around it).
    Unlike Gemini, this backend has no schema-constrained decoding, so the reply is
    free text that is *supposed* to be JSON. If the model writes two objects, the last
    one is taken (same rule as the earlier Claude pipeline)."""
    cleaned = re.sub(r"```(?:json)?", "", text or "")
    # strict=False accepts raw control characters (e.g. a literal newline) inside strings,
    # which local models sometimes emit; the object is re-serialised with json.dumps after.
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


def load_model(ocfg: dict):
    """Load model + processor once. Returns a dict used by `generate`."""
    import torch
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

    path = ocfg["model_path"]
    kwargs = dict(torch_dtype=torch.bfloat16, device_map="auto")
    if ocfg.get("attn_implementation"):
        kwargs["attn_implementation"] = ocfg["attn_implementation"]
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(path, **kwargs)
    if hasattr(model, "disable_talker"):
        model.disable_talker()      # we only want text; frees the speech-generation module
    processor = Qwen2_5OmniProcessor.from_pretrained(path)
    model.eval()
    return {"model": model, "processor": processor, "torch": torch}


def generate(bundle: dict, video_path, system_prompt: str, user_message: str,
             ocfg: dict) -> OmniResponse:
    from qwen_omni_utils import process_mm_info

    model, processor, torch = bundle["model"], bundle["processor"], bundle["torch"]
    use_audio = bool(ocfg.get("use_audio_in_video", False))
    video = {"type": "video", "video": str(video_path), "fps": ocfg.get("fps", 1)}
    if ocfg.get("max_pixels"):
        video["max_pixels"] = int(ocfg["max_pixels"])
    if ocfg.get("max_frames"):          # cap on sampled frames; frames are spread evenly over the video
        video["max_frames"] = int(ocfg["max_frames"])
    conversation = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": [video, {"type": "text", "text": user_message}]},
    ]
    try:
        text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_audio)
        inputs = processor(text=text, audio=audios, images=images, videos=videos,
                           return_tensors="pt", padding=True, use_audio_in_video=use_audio)
        inputs = inputs.to(model.device).to(model.dtype)
        n_in = inputs["input_ids"].shape[1]
        max_new = int(ocfg.get("max_new_tokens", 512))
        with torch.inference_mode():
            out = model.generate(**inputs, use_audio_in_video=use_audio, return_audio=False,
                                 do_sample=False, max_new_tokens=max_new)
        ids = out[0] if isinstance(out, tuple) else out   # (text_ids, audio) when audio is on
        new_ids = ids[:, n_in:]
        reply = processor.batch_decode(new_ids, skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)[0]
        n_out = int(new_ids.shape[1])
        return OmniResponse(text=reply.strip(), prompt_tokens=int(n_in), output_tokens=n_out,
                            finish_reason_name="LENGTH" if n_out >= max_new else "STOP",
                            model_version=str(ocfg.get("model_path")))
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def free_gpu_memory() -> None:
    """Release GPU memory still held by a failed call (an exception keeps its tensors
    alive until it has been handled, so the cache cannot be emptied inside `generate`)."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
