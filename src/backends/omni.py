"""Qwen2.5-Omni backend (local, Hugging Face transformers), text output only.

Input is a video (frames, plus its audio track when `use_audio_in_video` is on) with a
text message, or text alone (two-step, step 2). The speech module ("talker") is disabled;
only the text model ("thinker") generates.

Qwen2_5OmniForConditionalGeneration.generate() hands arguments to the thinker only when
they carry a `thinker_` prefix (an unprefixed max_new_tokens is ignored and the thinker
stops at its default of 1024 tokens), so the output cap and the constrained-decoding
function are passed as thinker_max_new_tokens / thinker_prefix_allowed_tokens_fn.
Checked against transformers 4.52.3.

Needs: torch, transformers (with Qwen2_5OmniForConditionalGeneration), accelerate,
qwen-omni-utils (video input), lm-format-enforcer (constrained decoding).
"""
from __future__ import annotations

import time
from pathlib import Path

from src.backends import Reply


class OmniBackend:
    local = True

    def __init__(self, cfg: dict, model_path: str | None = None):
        self.ocfg = dict(cfg["omni"])
        if model_path:
            self.ocfg["model_path"] = model_path
        self.name = self.ocfg.get("name") or Path(self.ocfg["model_path"]).name
        self.constrained = bool(self.ocfg.get("constrained_decoding", True))
        self.bundle = None

    def workers(self, task_cfg: dict) -> int:
        return 1                                    # one model on one GPU

    def settings(self, video: bool, max_new_tokens: int | None = None,
                 schema: bool = True) -> dict:
        s = {"model": self.name, "backend": "omni_local", "do_sample": False,
             "max_new_tokens": max_new_tokens, "dtype": "bfloat16"}
        if video:
            s.update({"use_audio_in_video": bool(self.ocfg.get("use_audio_in_video", False)),
                      "fps": self.ocfg.get("fps", 1), "max_frames": self.ocfg.get("max_frames"),
                      "max_pixels": self.ocfg.get("max_pixels")})
        if self.constrained and schema:   # free-text tasks (descriptions) have no schema
            s["constrained_decoding"] = "lm-format-enforcer"
        return s

    def load(self, need_schema: bool = True):
        """`need_schema=False` for free-text tasks: skips preparing the tokenizer for
        constrained decoding."""
        import torch
        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
        path = self.ocfg["model_path"]
        kwargs = dict(torch_dtype=torch.bfloat16, device_map="auto")
        if self.ocfg.get("attn_implementation"):
            kwargs["attn_implementation"] = self.ocfg["attn_implementation"]
        print(f"Loading {path} ...")
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(path, **kwargs)
        if hasattr(model, "disable_talker"):
            model.disable_talker()      # text only; frees the speech-generation module
        model.eval()
        processor = Qwen2_5OmniProcessor.from_pretrained(path)
        # End-of-turn tokens, passed to generate() explicitly so the thinker stops at the end
        # of its reply whatever its own generation config says.
        tok = processor.tokenizer
        gc = getattr(model.thinker, "generation_config", None)
        eos = getattr(gc, "eos_token_id", None)
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else ([eos] if eos is not None else []))
        for t in ("<|im_end|>", "<|endoftext|>"):
            i = tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i != tok.unk_token_id:
                eos_ids.add(i)
        if tok.eos_token_id is not None:
            eos_ids.add(tok.eos_token_id)
        self.bundle = {"model": model, "processor": processor, "torch": torch,
                       "constraint_data": None, "eos_ids": sorted(eos_ids)}
        if self.constrained and need_schema:
            from src import constrained
            t0 = time.time()
            self.bundle["constraint_data"] = constrained.tokenizer_data(
                processor.tokenizer, self.bundle["eos_ids"])
            print(f"Constrained decoding ({constrained.LIBRARY}): tokenizer prepared in "
                  f"{time.time() - t0:.0f}s")

    def generate(self, system_prompt: str, user_message: str, video: Path | None = None,
                 schema: dict | None = None, max_new_tokens: int | None = None) -> Reply:
        model, processor, torch = (self.bundle["model"], self.bundle["processor"],
                                   self.bundle["torch"])
        max_new = int(max_new_tokens or 1024)
        use_audio = bool(self.ocfg.get("use_audio_in_video", False)) and video is not None
        user_content = []
        if video is not None:
            v = {"type": "video", "video": str(video), "fps": self.ocfg.get("fps", 1)}
            if self.ocfg.get("max_pixels"):
                v["max_pixels"] = int(self.ocfg["max_pixels"])
            if self.ocfg.get("max_frames"):     # frames are spread evenly over the video
                v["max_frames"] = int(self.ocfg["max_frames"])
            user_content.append(v)
        user_content.append({"type": "text", "text": user_message})
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": user_content},
        ]
        gen = {"thinker_max_new_tokens": max_new, "thinker_eos_token_id": self.bundle["eos_ids"]}
        if schema is not None and self.bundle["constraint_data"] is not None:
            from src import constrained
            gen["thinker_prefix_allowed_tokens_fn"] = constrained.prefix_allowed_tokens_fn(
                self.bundle["constraint_data"], schema)
        t0 = time.time()
        try:
            text = processor.apply_chat_template(conversation, add_generation_prompt=True,
                                                 tokenize=False)
            if video is not None:
                from qwen_omni_utils import process_mm_info
                audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_audio)
                inputs = processor(text=text, audio=audios, images=images, videos=videos,
                                   return_tensors="pt", padding=True, use_audio_in_video=use_audio)
            else:
                inputs = processor(text=text, return_tensors="pt", padding=True)
            inputs = inputs.to(model.device).to(model.dtype)
            n_in = int(inputs["input_ids"].shape[1])
            with torch.inference_mode():
                out = model.generate(**inputs, use_audio_in_video=use_audio, return_audio=False,
                                     do_sample=False, **gen)
            ids = out[0] if isinstance(out, tuple) else out   # (text_ids, audio) with audio output
            new_ids = ids[:, n_in:]
            reply = processor.batch_decode(new_ids, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)[0].strip()
            n_out = int(new_ids.shape[1])
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if not reply:
            raise RuntimeError("empty response")
        return Reply(text=reply, finish_reason="LENGTH" if n_out >= max_new else "STOP",
                     model_version=str(self.ocfg["model_path"]),
                     usage={"prompt_tokens": n_in, "output_tokens": n_out, "thinking_tokens": None,
                            "total_tokens": n_in + n_out},
                     extra={"raw_text": reply, "seconds": round(time.time() - t0, 1)})

    def after_failure(self):
        from src.backends import free_gpu_memory
        free_gpu_memory()      # after an out-of-memory error, do not let it hit the next video
