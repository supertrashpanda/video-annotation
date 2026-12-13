"""Repetition rule for free-text descriptions (two-step pipeline, step 1 -> step 2).

Small local models sometimes fall into a repetition loop while writing a description:
the same block of text (a caption, a list of two or three items, an object list) is
written again and again until the token limit. This module applies one fixed,
deterministic rule before step 2 reads a description:

    A block of p characters (MIN_PERIOD <= p <= MAX_PERIOD) that is repeated REPEATS or
    more times in a row is kept once; the further complete copies are removed. Text before
    and after the repeated run is kept unchanged. If the run reaches the very end of the
    description (the model was cut off inside the loop), the incomplete copy at the end
    is dropped as well.

The rule looks only at the text. It does not use the human label, the model's
prediction or the finish reason, and it is applied to every description the same way.
The raw description in the step-1 file is never modified. The rule is part of the step-2
run signature (`loop_rule`), so runs with and without it have different run_ids.

A description that was cut off inside a loop still lacks the headings that would have
followed the loop; the rule does not add them (see `missing_headings`).
"""
from __future__ import annotations

import numpy as np

MIN_PERIOD = 8       # characters; shorter blocks (e.g. "哈哈哈哈哈") are not treated as loops
MAX_PERIOD = 600     # characters
REPEATS = 3          # consecutive copies needed to count as a loop
MAX_PASSES = 10      # a description can contain more than one loop

RULE = {"name": "collapse_repeated_blocks", "min_period": MIN_PERIOD,
        "max_period": MAX_PERIOD, "repeats": REPEATS}


def find_loop(text: str):
    """Earliest repeated run. Returns (start, period, run_end) or None, where `start` is
    where the first copy of the block begins and `run_end` is where the periodic run ends
    (the run can end in the middle of a copy)."""
    n = len(text)
    if n < MIN_PERIOD * REPEATS:
        return None
    a = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    best = None
    for p in range(MIN_PERIOD, min(MAX_PERIOD, n // REPEATS) + 1):
        need = (REPEATS - 1) * p
        eq = a[:-p] == a[p:]
        if int(eq.sum()) < need:
            continue
        d = np.diff(np.concatenate(([0], eq.view(np.int8), [0])))
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        ok = np.where(ends - starts >= need)[0]
        if len(ok):
            s, e = int(starts[ok[0]]), int(ends[ok[0]])
            if best is None or s < best[0]:
                best = (s, p, e + p)      # periodic over text[s : e + p]
    return best


def collapse_repeats(text: str):
    """Apply the rule. Returns (clean_text, info). `info` is None when nothing changed,
    else {"loops": n, "first_start": char index of the first loop, "chars_removed": n}."""
    clean, loops, first, removed = text, 0, None, 0
    for _ in range(MAX_PASSES):
        r = find_loop(clean)
        if r is None:
            break
        s, p, run_end = r
        if first is None:
            first = s
        k = (run_end - s) // p                      # complete copies in the run (>= REPEATS)
        keep_tail = clean[s + k * p:] if run_end < len(clean) else ""
        removed += len(clean) - (s + p) - len(keep_tail)
        clean = clean[: s + p] + keep_tail
        loops += 1
    if not loops:
        return text, None
    return clean, {"loops": loops, "first_start": first, "chars_removed": removed}
