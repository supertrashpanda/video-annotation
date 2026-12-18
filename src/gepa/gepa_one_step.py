"""GEPA prompt optimization for the Douyin video classifier (single-step pipeline, src.backends).

GEPA evolves two text components of the system prompt, `examples` and `clarifications`
(see prompts/mutable/douyin_label_v0.yaml). The codebook, template, JSON schema and decoding stay fixed.

Roles
    task LM        : backend "omni" (local Qwen2.5-Omni-7B, greedy) or "gemini"
    reflection LM  : a strong text LLM (for example gemini/gemini-2.5-pro), called once per iteration
    trainset       : data/splits/train_ids.txt  (GEPA draws reflection minibatches from here)
    valset         : data/splits/pilot50_ids.txt (GEPA scores every accepted candidate here)
    test set       : never touched here; evaluate the saved best prompt once with src.classify_video
                     and src.evaluate

Usage (repository root; GPU node for omni; GEMINI_API_KEY exported for the reflection LM):
    python -m src.gepa_omni --mock --max-metric-calls 80            # no GPU, no API key
    python -m src.gepa_omni --backend omni --max-metric-calls 600 --run-dir outputs/gepa/run1
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import yaml

from gepa import EvaluationBatch, GEPAAdapter, optimize

from src.backends import Reply, make_backend
from src.classify_video import (TASK, build_system_prompt, json_schema, parse_response,
                                user_message)
from src.codebook import MUTABLE_KEYS, load_codebook, load_mutable
from src.common import load_config, load_dataset, resolve, select_rows, video_path

REFLECTION_CONTEXT = """I am optimizing one part of the system prompt of a video classifier. The classifier is a small
multimodal model (Qwen2.5-Omni-7B). It sees a short Douyin video plus its title and must assign
one of the codebook categories and a subcategory. The prompt has a fixed codebook (never edited)
and two editable sections: "Examples" and "Clarifications". The section I am asking you to improve
is called "{component}"."""

REFLECTION_RULES = """Rules for the new text:
- Keep the same overall format as the current text (for "examples": one line per example, written as
  "- <Subcategory name>: <video title> (<English translation>)"; for "clarifications": short bullet rules
  grouped under headings).
- Use only subcategory names and category names that already appear in the current text or in the feedback.
- Examples must be copied from the video titles shown in the feedback above or kept from the current text.
  Do not invent titles.
- Prefer general boundary rules over rules that only fit one video. Keep the section reasonably short,
  because the model is small.
- Keep everything that already works; fix the mistakes shown in the feedback."""


def _reflection_template(component: str) -> str:
    """One template per component; GEPA replaces <curr_param> and <side_info>."""
    return (REFLECTION_CONTEXT.format(component=component)
            + "\n\nCurrent text of this section:\n```\n<curr_param>\n```\n\n"
            "Below are videos the classifier handled with this prompt: the input title, the classifier's output, "
            "and feedback that states the human label.\n```\n<side_info>\n```\n\n"
            + REFLECTION_RULES
            + "\n\nWrite the complete new text of the section inside one ``` block.")


# ----- data -----
def make_instances(df, cfg: dict) -> list[dict]:
    """One plain dict per video: this is what GEPA calls a DataInst."""
    desc_col = cfg["data"].get("desc_col", "desc")
    label_col = cfg["data"]["label_col"]
    return [{"vid": r["vid"], "desc": r.get(desc_col), "human_label": r[label_col]}
            for r in df.to_dict("records")]


# ----- adapter -----
class OmniAdapter(GEPAAdapter):
    """Connects GEPA to the video classifier through a src.backends backend.

    evaluate()                 : candidate -> system prompt -> backend.generate -> parse_response -> score 1.0/0.0
    make_reflective_dataset()  : turns the traces of a minibatch into text records for the reflection LM

    The backend must already be loaded (backend.load()) before optimize() starts.
    """

    def __init__(self, cfg: dict, backend, check_video_exists: bool = True):
        self.cfg = cfg
        self.backend = backend
        self.check_video_exists = check_video_exists
        tcfg = cfg[TASK]
        self.include_reasoning = bool(tcfg.get("include_reasoning", True))
        self.include_desc = bool(tcfg.get("include_desc", True))
        self.codebook = load_codebook(tcfg["codebook"])
        self.include_subcategory = bool(tcfg.get("include_subcategory", True)) and self.codebook.has_subcategories
        self.template = resolve(tcfg["prompt_template"]).read_text(encoding="utf-8")
        self.schema = json_schema(self.codebook, self.include_reasoning, self.include_subcategory)
        self.max_new = int(tcfg.get("max_new_tokens", 1024))   # same default as classify_video
        self._prompt_cache: dict[tuple, str] = {}

    def system_prompt(self, candidate: dict[str, str]) -> str:
        key = tuple(candidate.get(k, "") for k in MUTABLE_KEYS)
        if key not in self._prompt_cache:
            mutable = {k: candidate.get(k, "") for k in MUTABLE_KEYS}
            self._prompt_cache[key] = build_system_prompt(
                self.template, self.codebook, mutable, self.include_reasoning,
                self.include_subcategory, self.include_desc)
        return self._prompt_cache[key]

    def _run_one(self, inst: dict, system_prompt: str) -> dict:
        """Classify one video. Never raises: any failure becomes a record with score 0."""
        rec = {"vid": inst["vid"], "title": " ".join(str(inst.get("desc") or "").split()),
               "human_label": inst["human_label"], "raw_text": None, "finish_reason": None,
               "pred_label": None, "pred_subcategory": None, "subcategory_consistent": None,
               "reasoning": None, "error": None}
        try:
            path = video_path(self.cfg, inst["vid"])
            if self.check_video_exists and not path.exists():
                raise FileNotFoundError(f"video file not found: {path}")
            msg = user_message(inst.get("desc"), self.include_desc)
            reply = self.backend.generate(system_prompt, msg, video=path, schema=self.schema,
                                          max_new_tokens=self.max_new)
            rec["raw_text"], rec["finish_reason"] = reply.text, reply.finish_reason
            pred = parse_response(reply, self.codebook, self.include_reasoning, self.include_subcategory)
            rec.update(pred_label=pred["label"], pred_subcategory=pred["subcategory"],
                       subcategory_consistent=pred["subcategory_consistent"], reasoning=pred["reasoning"])
        except Exception as e:  # noqa: BLE001 - a single failure must not abort the whole optimization
            rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            self.backend.after_failure()   # frees GPU memory after an out-of-memory error
        return rec

    @staticmethod
    def _score(rec: dict) -> float:
        return 1.0 if rec["error"] is None and rec["pred_label"] == rec["human_label"] else 0.0

    # --- GEPAAdapter interface ---
    def evaluate(self, batch: list[dict], candidate: dict[str, str],
                 capture_traces: bool = False) -> EvaluationBatch:
        system_prompt = self.system_prompt(candidate)
        recs = [self._run_one(inst, system_prompt) for inst in batch]
        outputs = [{"pred_label": r["pred_label"], "pred_subcategory": r["pred_subcategory"],
                    "error": r["error"]} for r in recs]
        scores = [self._score(r) for r in recs]
        return EvaluationBatch(outputs=outputs, scores=scores,
                               trajectories=recs if capture_traces else None)

    def make_reflective_dataset(self, candidate: dict[str, str], eval_batch: EvaluationBatch,
                                components_to_update: list[str]) -> dict[str, list[dict]]:
        records = [self._reflective_record(t, s) for t, s in zip(eval_batch.trajectories, eval_batch.scores)]
        # Both components are judged on the same classification outcomes.
        return {comp: list(records) for comp in components_to_update}

    def _reflective_record(self, rec: dict, score: float) -> dict:
        inputs = {"Video title": rec["title"] or "(no title)",
                  "Note": "The model also received the video frames and audio, which are not shown here."}
        if rec["error"] is not None:
            outputs = {"Result": "no usable answer", "Finish reason": rec["finish_reason"],
                       "Raw reply": (rec["raw_text"] or "")[:400]}
            feedback = (f"The reply could not be used ({rec['error']}). The correct category is "
                        f"'{rec['human_label']}'. If the reply was cut off, the prompt may be too long or "
                        f"the model's reasoning too wordy; keep the Examples and Clarifications concise.")
            return {"Inputs": inputs, "Generated Outputs": outputs, "Feedback": feedback}

        outputs = {"Predicted category": rec["pred_label"],
                   "Predicted subcategory": rec["pred_subcategory"],
                   "Model reasoning": (rec["reasoning"] or "")[:600]}
        if score >= 1.0:
            feedback = f"Correct. The human label is '{rec['human_label']}'."
            if rec["subcategory_consistent"] is False:
                feedback += (" However, the predicted subcategory does not belong to the predicted category; "
                             "the subcategory and category should agree.")
        else:
            feedback = (f"Wrong. The human label is '{rec['human_label']}' but the model predicted "
                        f"'{rec['pred_label']}' (subcategory '{rec['pred_subcategory']}'). "
                        f"Explain which boundary the model got wrong and how the Examples or Clarifications "
                        f"could help it separate '{rec['human_label']}' from '{rec['pred_label']}'.")
        return {"Inputs": inputs, "Generated Outputs": outputs, "Feedback": feedback}


# ----- mock backend (same interface as src.backends.*Backend) -----
class MockBackend:
    """Fake classifier for tests without a GPU. It answers with the human label when the prompt
    contains the word BOOST, and with a wrong label for two thirds of the videos otherwise."""
    local = True
    name = "mock"

    def __init__(self, truth: dict[str, str], labels: list[str], parent_of: dict[str, str]):
        self.truth, self.labels, self.parent_of = truth, labels, parent_of

    def load(self, need_schema: bool = True):
        pass

    def generate(self, system_prompt: str, user_message: str, video: Path | None = None,
                 schema: dict | None = None, max_new_tokens: int | None = None) -> Reply:
        label = self.truth[video.stem]
        if "BOOST" not in system_prompt and zlib.crc32(video.stem.encode()) % 3:
            label = self.labels[(self.labels.index(label) + 1) % len(self.labels)]
        sub = next((s for s, parent in self.parent_of.items() if parent == label), "")
        return Reply(text=json.dumps({"reasoning": "mock reasoning", "subcategory": sub, "label": label}),
                     finish_reason="STOP")

    def after_failure(self):
        pass


def mock_reflection_lm(prompt) -> str:
    return "```\nBOOST: mock improved text\n```"


# ----- output -----
def _str_representer(dumper: yaml.Dumper, data: str):
    style = "|" if "\n" in data else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style=style)


def save_candidate_yaml(candidate: dict[str, str], path: Path, header: str) -> None:
    """Write a candidate in the same format as prompts/mutable/douyin_label_v0.yaml."""
    class _Dumper(yaml.SafeDumper):
        pass
    _Dumper.add_representer(str, _str_representer)
    body = {k: candidate[k].rstrip() + "\n" for k in MUTABLE_KEYS}
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(f"# {line}\n" for line in header.splitlines()) + "\n"
    text += yaml.dump(body, Dumper=_Dumper, allow_unicode=True, sort_keys=False, width=10_000)
    path.write_text(text, encoding="utf-8")


# ----- main -----
def _tqdm_available() -> bool:
    try:
        import tqdm  # noqa: F401
        return True
    except ImportError:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=("omni", "gemini"), default="omni",
                    help="task model backend (src.backends); the reflection LM is set separately")
    ap.add_argument("--model-path", help="local model folder (omni); overrides omni.model_path in the config")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--train-ids", default="data/splits/train_ids.txt")
    ap.add_argument("--val-ids", default="data/splits/pilot50_ids.txt")
    ap.add_argument("--train-limit", type=int, help="use only the first N train videos (quick trials)")
    ap.add_argument("--val-limit", type=int, help="use only the first N validation videos")
    ap.add_argument("--reflection-lm", default="gemini/gemini-2.5-pro",
                    help="litellm model name for the reflection LM (needs GEMINI_API_KEY for Gemini)")
    ap.add_argument("--max-metric-calls", type=int, default=600,
                    help="total budget of single-video evaluations (each costs one backend call)")
    ap.add_argument("--minibatch-size", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-dir", default="outputs/gepa/run1")
    ap.add_argument("--out-yaml", default="prompts/mutable/douyin_label_v1.yaml")
    ap.add_argument("--mock", action="store_true", help="fake classifier and fake reflection LM (no GPU, no API)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg[TASK]
    codebook = load_codebook(tcfg["codebook"])

    # Seed candidate = current mutable prompt file (only the optimized components).
    seed_path = tcfg["mutable_prompt"]
    seed = load_mutable(seed_path, codebook)
    seed_candidate = {k: seed[k] for k in MUTABLE_KEYS}

    df = load_dataset(cfg)
    train_df = select_rows(df, args.train_ids, args.train_limit)
    val_df = select_rows(df, args.val_ids, args.val_limit)
    if not args.mock:   # keep only videos that are downloaded
        train_df = train_df[train_df["vid"].map(lambda v: video_path(cfg, v).exists())]
        val_df = val_df[val_df["vid"].map(lambda v: video_path(cfg, v).exists())]
    overlap = set(train_df["vid"]) & set(val_df["vid"])
    if overlap:
        raise SystemExit(f"{len(overlap)} videos are in both train and val; fix the id files.")
    trainset, valset = make_instances(train_df, cfg), make_instances(val_df, cfg)
    print(f"train={len(trainset)}  val={len(valset)}  seed components={list(seed_candidate)}")
    if not trainset or not valset:
        raise SystemExit("Empty train or val set (are the videos downloaded?).")

    if args.mock:
        truth = {i["vid"]: i["human_label"] for i in trainset + valset}
        backend = MockBackend(truth, codebook.label_names, codebook.parent_of)
        reflection_lm = mock_reflection_lm
    else:
        backend = make_backend(args.backend, cfg, TASK, args.model_path)
        reflection_lm = args.reflection_lm
    backend.load()      # model weights / API client; also prepares constrained decoding for omni

    adapter = OmniAdapter(cfg, backend, check_video_exists=not args.mock)

    result = optimize(
        seed_candidate=seed_candidate,
        trainset=trainset,
        valset=valset,
        adapter=adapter,
        reflection_lm=reflection_lm,
        reflection_prompt_template={k: _reflection_template(k) for k in MUTABLE_KEYS},
        reflection_minibatch_size=args.minibatch_size,
        candidate_selection_strategy="pareto",
        module_selector="round_robin",
        use_merge=False,
        max_metric_calls=args.max_metric_calls,
        cache_evaluation=True,      # decoding is greedy, so identical (prompt, video) pairs can be reused
        run_dir=str(resolve(args.run_dir)),
        seed=args.seed,
        raise_on_exception=False,
        display_progress_bar=_tqdm_available(),
    )

    best = result.best_candidate
    scores = result.val_aggregate_scores
    print(f"\ncandidates explored: {len(result.candidates)}")
    print(f"val accuracy: seed={scores[0]:.3f}  best={scores[result.best_idx]:.3f} (candidate #{result.best_idx})")

    out_yaml = resolve(args.out_yaml)
    header = (f"Optimized by GEPA (src/gepa_omni.py), backend {backend.name}. val accuracy {scores[0]:.3f} -> "
              f"{scores[result.best_idx]:.3f} on {Path(args.val_ids).name}; "
              f"train={Path(args.train_ids).name}; max_metric_calls={args.max_metric_calls}.\n"
              f"Seed: {seed_path}. To use it, set classify_video.mutable_prompt to this file, "
              f"run src.classify_video on the test ids once, then src.evaluate.")
    save_candidate_yaml(best, out_yaml, header)
    print(f"Saved best candidate to {out_yaml}")
    (resolve(args.run_dir) / "best_candidate.json").write_text(
        json.dumps(best, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()