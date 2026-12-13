"""Schema-constrained decoding for local Hugging Face transformers models.

Gemini enforces the output JSON schema on Google's side (response_schema in
src.classify_video). A local model run with transformers' `generate()` has no such
mechanism, so a reply can name a label outside the codebook, or no label at all. This
module adds the same guarantee locally with lm-format-enforcer: at every generation step
only tokens that keep the reply a valid instance of the JSON schema are allowed. The
reply is therefore always a JSON object with `reasoning`, `subcategory` and `label` in
that order, the label one of the codebook's categories and the subcategory one of its
subcategories.

The schema comes from src.classify_video.json_schema, the same definition the Gemini
schema is built from.

lm-format-enforcer's own transformers integration imports
`transformers.tokenization_utils.PreTrainedTokenizerBase`, which transformers 5 no longer
has; the few lines needed are reproduced here so the module works with transformers 4.x
and 5.x.

Usage:
    data = tokenizer_data(tokenizer)                    # once per run (scans the vocabulary)
    fn = prefix_allowed_tokens_fn(data, schema)         # once per video
    model.generate(**inputs, prefix_allowed_tokens_fn=fn, ...)
    # Qwen2.5-Omni: pass it as thinker_prefix_allowed_tokens_fn=fn
"""
from __future__ import annotations

import functools

LIBRARY = "lm-format-enforcer"


def _regular_tokens(tokenizer, vocab_size: int) -> list[tuple[int, str, bool]]:
    """(token id, token string, starts a new word) for every non-special token."""
    token_0 = tokenizer.encode("0", add_special_tokens=False)[-1]
    special = set(tokenizer.all_special_ids)
    out = []
    for idx in range(vocab_size):
        if idx in special:
            continue
        # Decoding after "0" keeps a leading space that decoding the token alone drops.
        after_0 = tokenizer.decode([token_0, idx])[1:]
        alone = tokenizer.decode([idx])
        out.append((idx, after_0, len(after_0) > len(alone)))
    return out


def _decode(tokenizer, tokens: list[int]) -> str:
    return tokenizer.decode(tokens).rstrip("�")


def tokenizer_data(tokenizer, eos_token_id=None):
    """Precompute the tokenizer prefix tree; reuse it for every video of a run.
    `eos_token_id` may be a list (e.g. from model.generation_config); generation may end
    on any of them once the JSON object is complete."""
    from lmformatenforcer import TokenEnforcerTokenizerData
    vocab_size = len(tokenizer)
    eos = eos_token_id if eos_token_id is not None else tokenizer.eos_token_id
    return TokenEnforcerTokenizerData(_regular_tokens(tokenizer, vocab_size),
                                      functools.partial(_decode, tokenizer), eos,
                                      False, vocab_size)


def prefix_allowed_tokens_fn(data, schema: dict):
    """A `prefix_allowed_tokens_fn` for transformers' generate(). Make a new one per video.
    Keys are forced into the order of the schema's `required` list."""
    from lmformatenforcer import JsonSchemaParser, TokenEnforcer
    parser = JsonSchemaParser(schema)
    enforcer = TokenEnforcer(data, parser)
    # TokenEnforcer replaces the parser's config (to set the tokenizer's alphabet), so the
    # key order (that of `required`: reasoning -> subcategory -> label) is set on that new
    # config, which all sub-parsers share.
    # Raw control characters inside strings are still possible (lm-format-enforcer's
    # free-text shortcut allows them); src.backends.extract_json parses with strict=False.
    parser.config.force_json_field_order = True

    eos = data.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    state = {"n_prompt": None}

    def fn(batch_id, sent):
        # The first sequence seen is taken as the prompt; later ones extend it.
        seq = sent.tolist()
        if state["n_prompt"] is None:
            state["n_prompt"] = len(seq)
        allowed = enforcer.get_allowed_tokens(seq).allowed_tokens
        # End-of-sequence is allowed only once the JSON object is complete. From then on
        # the enforcer would also allow trailing whitespace; stop instead, so the model
        # cannot spend the rest of max_new_tokens on blanks.
        if len(seq) > state["n_prompt"]:
            stop = [t for t in allowed if t in eos_ids]
            if stop:
                return stop
        return allowed
    return fn
