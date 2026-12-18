"""GEPA prompt optimization for step 2 of the two-step pipeline (description + title -> label).

Step 1 (src.describe_video) is run once beforehand and its descriptions are cached in a .jsonl
file. GEPA then optimizes only the mutable prompt components of step 2, `examples` and
`clarifications` (prompts/mutable/douyin_label_v0.yaml), and calls only the step-2 model.
The codebook, template, JSON schema, decoding and the repetition rule (src.loops) stay fixed.

Roles
    step-2 model   : --backend omni (Qwen2.5-Omni, text-only input), text_lm (Qwen3-8B) or gemini
    reflection LM  : a strong text LLM, for example gemini/gemini-2.5-pro (GEMINI_API_KEY)
    trainset       : data/splits/train_ids.txt   (reflection minibatches are drawn from here)
    valset         : data/splits/pilot50_ids.txt (every accepted candidate is scored here)
    test set       : never touched here

Usage (repository root, after src.describe_video has written the descriptions):
    python -m src.gepa_two_step --mock --max-metric-calls 80        # no GPU, no API key
    python -m src.gepa_two_step --backend omni --model-path /path/to/Qwen2.5-Omni-7B \
        --descriptions <describe run_id> --max-metric-calls 600
"""
from __future__ import annotations

import argparse
import json
import random
import zlib
from pathlib import Path
from types import SimpleNamespace

import yaml

from gepa import EvaluationBatch, GEPAAdapter, optimize
from gepa.core.data_loader import ListDataLoader
from gepa.strategies.batch_sampler import EpochShuffledBatchSampler
from gepa.utils import MaxCandidateProposalsStopper

from src import classify_text as ct
from src.backends import Reply, make_backend
from src.classify_video import build_system_prompt, json_schema, parse_response
from src.codebook import MUTABLE_KEYS
from src.common import load_config, load_dataset, resolve, select_rows

REFLECTION_CONTEXT = """I am optimizing one part of the system prompt of a text classifier. The classifier is a small
language model. For each Douyin short video it reads the title posted with the video and a text
description of the video (written by another model that watched it; the classifier never sees the
video itself) and must assign one codebook category and a subcategory. The prompt has a fixed codebook
(never edited) and two editable sections: "Examples" and "Clarifications". The section I am asking you
to improve is called "{component}"."""

REFLECTION_RULES = """Rules for the new text:
- Keep the same overall format as the current text (for "examples": one line per example, written as
  "- <Subcategory name>: <video title> (<English translation>)"; for "clarifications": short bullet rules
  grouped under headings).
- Use only subcategory names and category names that already appear in the current text or in the feedback.
- Examples must be copied from the video titles shown in the feedback above or kept from the current text.
  Do not invent titles.
- Prefer general boundary rules over rules that only fit one video. Rules should refer to cues that a
  description can contain (what is said, on-screen text, who appears, setting, tone), not to the video itself.
- Keep the section reasonably short, because the model is small.
- Keep everything that already works; fix the mistakes shown in the feedback."""


def _reflection_template(component: str) -> str:
    """One template per component; GEPA replaces <curr_param> and <side_info>."""
    return (REFLECTION_CONTEXT.format(component=component)
            + "\n\nCurrent text of this section:\n```\n<curr_param>\n```\n\n"
            "Below are videos the classifier handled with this prompt: the input (title and description excerpt), "
            "the classifier's output, and feedback that states the human label.\n```\n<side_info>\n```\n\n"
            + REFLECTION_RULES
            + "\n\nWrite the complete new text of the section inside one ``` block.")


# ----- data -----
def make_instances(df, cfg: dict) -> list[dict]:
    """One plain dict per video (GEPA's DataInst), built from step-1 description records."""
    desc_col = cfg["data"].get("desc_col", "desc")
    out = []
    for r in df.to_dict("records"):
        out.append({"vid": r["vid"], "title": r.get(desc_col), "description": r["description"],
                    "human_label": r["human_label"],
                    "description_finish_reason": r.get("finish_reason"),
                    "description_degenerate": bool(r.get("description_degenerate"))})
    return out


def placeholder_descriptions(cfg: dict, ids_file: str, limit: int | None):
    """Mock mode without a descriptions file: dataset rows with a dummy description."""
    df = select_rows(load_dataset(cfg), ids_file, limit).copy()
    df["description"] = "SPEECH: placeholder. ON-SCREEN TEXT: None. PEOPLE: None. VISUALS: None. SOUND: None. SEQUENCE: None."
    df["human_label"] = df[cfg["data"]["label_col"]]
    return df


# Paired runs: precompute GEPA's epoch shuffles independently of parent selection.
class FixedMinibatches:
    def __init__(self, trainset, args):
        # Plan E: replay the shared video IDs in the same order for both conditions.
        if args.minibatch_schedule:
            schedule = json.loads(resolve(args.minibatch_schedule).read_text())
            index = {row["vid"]: i for i, row in enumerate(trainset)}
            self.batches = [[index[vid] for vid in batch] for batch in schedule]
            return

        loader = ListDataLoader(trainset)
        sampler = EpochShuffledBatchSampler(args.minibatch_size, random.Random(args.seed))
        self.batches = [sampler.next_minibatch_ids(loader, SimpleNamespace(i=i)) for i in range(args.iterations)]
        schedule = [[trainset[j]["vid"] for j in batch] for batch in self.batches]
        path = resolve(args.run_dir) / "minibatch_schedule.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(schedule, indent=2) + "\n", encoding="utf-8")

    def next_minibatch_ids(self, loader, state):
        return self.batches[state.i]


def round_component(state, *_):
    # Alternate by iteration, independent of the selected parent's history.
    return [MUTABLE_KEYS[state.i % len(MUTABLE_KEYS)]]


# ----- adapter -----
class TwoStepAdapter(GEPAAdapter):
    """Connects GEPA to step 2 (description + title -> label) through a src.backends backend.

    evaluate()                 : candidate -> system prompt -> backend.generate -> parse_response -> score 1.0/0.0
    make_reflective_dataset()  : turns the traces of a minibatch into text records for the reflection LM
    """

    def __init__(self, cfg: dict, backend, setup: dict, excerpt_chars: int = 1500):
        self.cfg = cfg
        self.backend = backend
        self.setup = setup                      # result of src.classify_text.shared_setup(cfg)
        self.excerpt_chars = excerpt_chars
        self.template = resolve(cfg[ct.SHARED]["prompt_template"]).read_text(encoding="utf-8")
        self.schema = json_schema(setup["codebook"], setup["include_reasoning"], setup["include_subcategory"])
        self.max_new = int(cfg[ct.TASK].get("max_new_tokens", 1024))   # same default as classify_text
        self._prompt_cache: dict[tuple, str] = {}

    def system_prompt(self, candidate: dict[str, str]) -> str:
        key = tuple(candidate.get(k, "") for k in MUTABLE_KEYS)
        if key not in self._prompt_cache:
            s = self.setup
            mutable = {k: candidate.get(k, "") for k in MUTABLE_KEYS}
            self._prompt_cache[key] = build_system_prompt(
                self.template, s["codebook"], mutable, s["include_reasoning"],
                s["include_subcategory"], mode=ct.MODE)
        return self._prompt_cache[key]

    def _run_one(self, inst: dict, system_prompt: str) -> dict:
        """Classify one description. Never raises: any failure becomes a record with score 0."""
        rec = {"vid": inst["vid"], "title": " ".join(str(inst.get("title") or "").split()),
               "description": inst["description"], "human_label": inst["human_label"],
               "description_finish_reason": inst.get("description_finish_reason"),
               "raw_text": None, "finish_reason": None, "pred_label": None, "pred_subcategory": None,
               "subcategory_consistent": None, "reasoning": None, "error": None}
        s = self.setup
        try:
            msg = ct.user_message(inst.get("title"), inst["description"])
            reply = self.backend.generate(system_prompt, msg, schema=self.schema,
                                          max_new_tokens=self.max_new)
            rec["raw_text"], rec["finish_reason"] = reply.text, reply.finish_reason
            pred = parse_response(reply, s["codebook"], s["include_reasoning"], s["include_subcategory"])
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

    def _excerpt(self, text: str) -> str:
        text = text.strip()
        if len(text) <= self.excerpt_chars:
            return text
        return text[:self.excerpt_chars] + f" ... [{len(text) - self.excerpt_chars} more characters not shown]"

    def _reflective_record(self, rec: dict, score: float) -> dict:
        inputs = {"Video title": rec["title"] or "(no title)",
                  "Video description (excerpt)": self._excerpt(rec["description"])}
        if rec["description_finish_reason"] in ("LENGTH", "MAX_TOKENS"):
            inputs["Description note"] = "The description was cut off by the length limit of the describing model."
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
                        f"Explain which cue in the title or description should have led to '{rec['human_label']}' "
                        f"and how the Examples or Clarifications could help the model separate "
                        f"'{rec['human_label']}' from '{rec['pred_label']}'.")
        return {"Inputs": inputs, "Generated Outputs": outputs, "Feedback": feedback}


# ----- mock backend (same interface as src.backends.*Backend) -----
class MockBackend:
    """Fake step-2 model for tests without a GPU. It answers with the human label when the prompt
    contains the word BOOST, and with a wrong label for two thirds of the inputs otherwise."""
    local = True
    name = "mock"

    def __init__(self, truth_by_message: dict[str, str], labels: list[str], parent_of: dict[str, str]):
        self.truth, self.labels, self.parent_of = truth_by_message, labels, parent_of

    def load(self, need_schema: bool = True):
        pass

    def generate(self, system_prompt: str, user_message: str, video: Path | None = None,
                 schema: dict | None = None, max_new_tokens: int | None = None) -> Reply:
        label = self.truth[user_message]
        if "BOOST" not in system_prompt and zlib.crc32(user_message.encode()) % 3:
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
    ap.add_argument("--descriptions", help="step-1 description run file (.jsonl) or its run_id "
                    "(required unless --mock)")
    ap.add_argument("--backend", choices=("omni", "text_lm", "gemini"), default="omni",
                    help="step-2 model backend (src.backends); the reflection LM is set separately")
    ap.add_argument("--model-path", help="local model folder (omni, text_lm); overrides the config")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--train-ids", default="data/splits/train_ids.txt")
    ap.add_argument("--val-ids", default="data/splits/pilot50_ids.txt")
    ap.add_argument("--train-limit", type=int, help="use only the first N train videos (quick trials)")
    ap.add_argument("--val-limit", type=int, help="use only the first N validation videos")
    ap.add_argument("--keep-loops", action="store_true",
                    help="use descriptions as written (no repetition rule); the default matches src.classify_text")
    ap.add_argument("--excerpt-chars", type=int, default=1500,
                    help="characters of each description shown to the reflection LM")
    ap.add_argument("--reflection-lm", default="gemini/gemini-2.5-pro",
                    help="litellm model name for the reflection LM (needs GEMINI_API_KEY for Gemini)")
    # Paired runs stop by iteration count instead of evaluation cost.
    budget = ap.add_mutually_exclusive_group()
    budget.add_argument("--max-metric-calls", type=int, default=600,
                        help="total budget of single-description evaluations (each costs one step-2 call)")
    budget.add_argument("--iterations", type=int, help="fixed rounds with identical minibatches for paired runs")
    # Plan E: both runs use the same schedule and starting prompt.
    budget.add_argument("--minibatch-schedule", help="JSON list of video IDs per round, fixing both the round count and batch size")
    ap.add_argument("--mutable-prompt", help="Initial step-2 prompt YAML")
    ap.add_argument("--minibatch-size", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-dir", default="outputs/gepa/two_step_run1")
    ap.add_argument("--out-yaml", default="prompts/mutable/douyin_label_v1_two_step.yaml")
    ap.add_argument("--mock", action="store_true", help="fake step-2 model and fake reflection LM (no GPU, no API)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.mutable_prompt:
        cfg[ct.SHARED]["mutable_prompt"] = args.mutable_prompt
    setup = ct.shared_setup(cfg)     # codebook, flags and the seed mutable parts exactly as classify_text builds them
    codebook = setup["codebook"]
    seed_candidate = {k: setup["mutable"].get(k, "") for k in MUTABLE_KEYS}

    if args.descriptions:
        desc_file, desc_recs, all_df = ct.load_descriptions(args.descriptions, cfg, None, None,
                                                            use_loop_rule=not args.keep_loops)
        # Keep identical video ordering across experimental conditions.
        all_df = all_df.sort_values("vid")  # Sort before applying train and validation limits.
        train_df = select_rows(all_df, args.train_ids, args.train_limit)
        val_df = select_rows(all_df, args.val_ids, args.val_limit)
        wanted_train = select_rows(load_dataset(cfg), args.train_ids, args.train_limit)
        wanted_val = select_rows(load_dataset(cfg), args.val_ids, args.val_limit)
        miss_train = len(wanted_train) - len(train_df)
        miss_val = len(wanted_val) - len(val_df)
        print(f"Descriptions: {desc_file.name} ({len(desc_recs)} videos)")
        if miss_train or miss_val:
            raise SystemExit(f"Missing descriptions: {miss_train} train and {miss_val} val videos. "
                             f"Run src.describe_video for them (same settings) and retry.")
    elif args.mock:
        print("Mock mode without --descriptions: using placeholder descriptions.")
        train_df = placeholder_descriptions(cfg, args.train_ids, args.train_limit)
        val_df = placeholder_descriptions(cfg, args.val_ids, args.val_limit)
    else:
        raise SystemExit("--descriptions is required (the run_id printed by src.describe_video).")

    overlap = set(train_df["vid"]) & set(val_df["vid"])
    if overlap:
        raise SystemExit(f"{len(overlap)} videos are in both train and val; fix the id files.")
    trainset, valset = make_instances(train_df, cfg), make_instances(val_df, cfg)
    if not trainset or not valset:
        raise SystemExit("Empty train or val set.")
    n_deg = sum(i["description_degenerate"] for i in trainset + valset)
    print(f"train={len(trainset)}  val={len(valset)}  seed components={list(seed_candidate)}  "
          f"descriptions changed by the repetition rule: {n_deg}")

    if args.mock:
        truth = {ct.user_message(i["title"], i["description"]): i["human_label"] for i in trainset + valset}
        backend = MockBackend(truth, codebook.label_names, codebook.parent_of)
        reflection_lm = mock_reflection_lm
    else:
        backend = make_backend(args.backend, cfg, ct.TASK, args.model_path)
        reflection_lm = args.reflection_lm
    backend.load()      # model weights / API client; also prepares constrained decoding for local models

    adapter = TwoStepAdapter(cfg, backend, setup, excerpt_chars=args.excerpt_chars)
    if adapter.system_prompt(seed_candidate) != setup["system_prompt"]:
        raise SystemExit("Internal check failed: the adapter's seed prompt differs from classify_text's prompt.")

    # In paired runs, every round gets one reflection, even on a perfect minibatch.
    if args.iterations is None and not args.minibatch_schedule:
        budget_info = f"max_metric_calls={args.max_metric_calls}"
        options = dict(max_metric_calls=args.max_metric_calls, reflection_minibatch_size=args.minibatch_size,
                       module_selector="round_robin", raise_on_exception=False)
    else:
        # Plan E: use the actual batch count and size from the shared schedule.
        sampler = FixedMinibatches(trainset, args)
        iterations = len(sampler.batches)
        budget_info = f"iterations={iterations}, minibatch_size={len(sampler.batches[0])}, seed={args.seed}"
        options = dict(batch_sampler=sampler, stop_callbacks=MaxCandidateProposalsStopper(iterations),
                       module_selector=round_component, skip_perfect_score=False, raise_on_exception=True)
    print(f"Budget: {budget_info}; the seed alone costs {len(valset)} (full val pass).")
    result = optimize(
        seed_candidate=seed_candidate,
        trainset=trainset,
        valset=valset,
        adapter=adapter,
        reflection_lm=reflection_lm,
        reflection_prompt_template={k: _reflection_template(k) for k in MUTABLE_KEYS},
        candidate_selection_strategy="pareto",
        use_merge=False,
        cache_evaluation=True,      # decoding is greedy, so identical (prompt, description) pairs can be reused
        run_dir=str(resolve(args.run_dir)),
        seed=args.seed,
        display_progress_bar=_tqdm_available(),
        **options,
    )

    best = result.best_candidate
    scores = result.val_aggregate_scores
    print(f"\ncandidates explored: {len(result.candidates)}")
    print(f"val accuracy: seed={scores[0]:.3f}  best={scores[result.best_idx]:.3f} (candidate #{result.best_idx})")

    out_yaml = resolve(args.out_yaml)
    header = (f"Optimized by GEPA for step 2 (src/gepa_two_step.py), backend {backend.name}. "
              f"val accuracy {scores[0]:.3f} -> {scores[result.best_idx]:.3f} on {Path(args.val_ids).name}; "
              f"train={Path(args.train_ids).name}; {budget_info}; "
              f"descriptions={args.descriptions or 'placeholder (mock)'}.\n"
              f"Seed: {cfg[ct.SHARED].get('mutable_prompt')}. To use it, point classify_video.mutable_prompt "
              f"in a copy of config.yaml to this file, run src.classify_text with --config <copy> on the "
              f"test ids once, then src.evaluate.")
    save_candidate_yaml(best, out_yaml, header)
    print(f"Saved best candidate to {out_yaml}")
    (resolve(args.run_dir) / "best_candidate.json").write_text(
        json.dumps(best, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
