"""Local text-only language model backend (e.g. Qwen3-8B), Hugging Face transformers,
CPU or GPU. Text input only: used for two-step, step 2."""
from __future__ import annotations

import os
import time
from pathlib import Path

from src.backends import Reply
from src.common import resolve


class TextLMBackend:
    local = True

    def __init__(self, cfg: dict, model_path: str | None = None):
        self.tcfg = dict(cfg["text_lm"])
        if model_path:
            self.tcfg["model_path"] = model_path
        self.name = Path(self.tcfg["model_path"]).name
        self.constrained = bool(self.tcfg.get("constrained_decoding", True))
        self.bundle = None

    def workers(self, task_cfg: dict) -> int:
        return 1

    def settings(self, video: bool, max_new_tokens: int | None = None,
                 schema: bool = True) -> dict:
        if video:
            raise SystemExit("The text_lm backend takes text only; use gemini or omni for video.")
        s = {"backend": "transformers", "model": self.name,
             "dtype": self.tcfg.get("dtype", "bfloat16"), "decoding": "greedy",
             "enable_thinking": self.tcfg.get("enable_thinking"),
             "max_new_tokens": max_new_tokens}
        if self.constrained and schema:   # free-text tasks (descriptions) have no schema
            s["constrained_decoding"] = "lm-format-enforcer"
        return s

    def load(self, need_schema: bool = True):
        """`need_schema=False` for free-text tasks: skips preparing the tokenizer for
        constrained decoding."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        threads = int(os.environ.get("SLURM_CPUS_PER_TASK") or self.tcfg.get("cpu_threads") or 0)
        if threads:
            torch.set_num_threads(threads)
        device = self.tcfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = getattr(torch, self.tcfg.get("dtype", "bfloat16"))
        local = resolve(self.tcfg["model_path"])
        path = str(local) if local.exists() else self.tcfg["model_path"]  # else a Hugging Face id
        print(f"Loading {path} ...")
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype).to(device).eval()
        self.bundle = {"model": model, "tokenizer": tok, "torch": torch, "device": device,
                       "constraint_data": None}
        if self.constrained and need_schema:
            from src import constrained
            t0 = time.time()
            self.bundle["constraint_data"] = constrained.tokenizer_data(
                tok, getattr(model.generation_config, "eos_token_id", None))
            print(f"Constrained decoding ({constrained.LIBRARY}): tokenizer prepared in "
                  f"{time.time() - t0:.0f}s")
        print(f"Model on {device} ({torch.get_num_threads()} CPU threads)")

    def generate(self, system_prompt: str, user_message: str, video: Path | None = None,
                 schema: dict | None = None, max_new_tokens: int | None = None) -> Reply:
        if video is not None:
            raise RuntimeError("text_lm backend got a video")
        model, tok, torch = self.bundle["model"], self.bundle["tokenizer"], self.bundle["torch"]
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}]
        kwargs = {}
        if self.tcfg.get("enable_thinking") is not None:   # Qwen3 chat-template switch
            kwargs["enable_thinking"] = bool(self.tcfg["enable_thinking"])
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
        enc = tok(text, return_tensors="pt")
        # only these two: some tokenizers add token_type_ids, which generate() rejects
        inputs = {k: enc[k].to(self.bundle["device"]) for k in ("input_ids", "attention_mask")}
        n_in = int(inputs["input_ids"].shape[1])
        max_new = int(max_new_tokens or 1024)
        gen = {}
        if schema is not None and self.bundle["constraint_data"] is not None:
            from src import constrained
            gen["prefix_allowed_tokens_fn"] = constrained.prefix_allowed_tokens_fn(
                self.bundle["constraint_data"], schema)
        t0 = time.time()
        with torch.inference_mode():
            out = model.generate(**inputs, do_sample=False, max_new_tokens=max_new,
                                 temperature=None, top_p=None, top_k=None, **gen)
        new_ids = out[0, n_in:]
        n_out = int(new_ids.shape[0])
        reply = tok.decode(new_ids, skip_special_tokens=True).strip()
        if not reply:
            raise RuntimeError("empty response")
        return Reply(text=reply, finish_reason="LENGTH" if n_out >= max_new else "STOP",
                     model_version=str(self.tcfg["model_path"]),
                     usage={"prompt_tokens": n_in, "output_tokens": n_out, "thinking_tokens": None,
                            "total_tokens": n_in + n_out},
                     extra={"raw_text": reply, "seconds": round(time.time() - t0, 1)})

    def after_failure(self):
        from src.backends import free_gpu_memory
        free_gpu_memory()
