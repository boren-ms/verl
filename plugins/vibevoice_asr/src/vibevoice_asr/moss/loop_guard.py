"""Decode-side loop guard for M1 windows: detect a degenerate window output and re-decode it in halves.

A window is flagged when any of these fire on its raw output:

* ``length``: the generation hit the token cap (``finish_reason == "length"`` or ``truncated``);
* ``ngram``: the upstream VibeVoice repetition detector (``format.has_loop``: a 10+ character pattern
  or a 2-5 word phrase repeated 10+ times) fires anywhere in the text;
* ``stall``: the timestamps stop advancing: more than ``stall_chars`` characters were generated since
  the largest timestamp last increased (counted from the first timestamp);
* ``overlong``: more than ``max_tokens_per_s`` generated tokens per second of window audio.

A flagged window is split into two halves that are decoded again (one batched ``generate`` call per
depth); a half that is still flagged is split again until ``max_depth`` or until a half would be
shorter than ``min_seconds``. Halves keep the parent's ``keep`` range split at the cut, so overlap
stitching still owns every instant once. The halves replace the parent in ``windows`` (new unique
``index`` values, so M2 linking treats them as separate windows); the replaced parents are kept in the
returned record for diagnosis.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from .format import has_loop

TIMESTAMP_RE = re.compile(r"\[(\d+(?:\.\d+)?)\]")


@dataclass(frozen=True)
class GuardConfig:
    max_tokens_per_s: float = 20.0
    stall_chars: int = 3000
    min_seconds: float = 60.0
    max_depth: int = 2


def stall_chars(raw: str) -> int:
    """Characters generated since the largest timestamp last increased (0 without timestamps)."""
    best, since = None, None
    for match in TIMESTAMP_RE.finditer(raw):
        value = float(match.group(1))
        if best is None or value > best:
            best, since = value, match.end()
    return 0 if since is None else len(raw) - since


def reasons(window: dict, config: GuardConfig) -> list[str]:
    out = []
    if window.get("finish_reason") == "length" or window.get("truncated") in (True, "True"):
        out.append("length")
    raw = window.get("raw") or ""
    if has_loop(raw):
        out.append("ngram")
    if stall_chars(raw) > config.stall_chars:
        out.append("stall")
    if int(window.get("generated_tokens") or 0) > config.max_tokens_per_s * float(window["length"]):
        out.append("overlong")
    return out


def halves(window: dict) -> list[tuple[float, float, tuple[float, float] | None]]:
    offset, length = float(window["offset"]), float(window["length"])
    mid = round(offset + length / 2, 6)
    keep = window.get("keep")
    return [
        (offset, round(mid - offset, 6), None if keep is None else (keep[0], max(keep[0], min(mid, keep[1])))),
        (mid, round(offset + length - mid, 6), None if keep is None else (min(keep[1], max(mid, keep[0])), keep[1])),
    ]


def guard_windows(windows, wav, sr, generate, *, prompt_text, max_new_tokens, config: GuardConfig):
    """Return ``(windows, record)``; ``windows`` has every flagged window replaced by its re-decoded halves."""
    next_index = max(w["index"] for w in windows) + 1
    final = []
    pending = []
    for w in windows:
        r = reasons(w, config)
        (pending if r else final).append((w, r, 0))
    replaced, spent = [], 0.0
    while pending:
        split, kept = [], []
        for w, r, depth in pending:
            if depth < config.max_depth and float(w["length"]) / 2 >= config.min_seconds:
                split.append((w, r, depth))
            else:
                kept.append({**w, "loop_reasons": r})
        final += [(w, None, None) for w in kept]
        if not split:
            break
        specs = [(w, r, depth, h) for w, r, depth in split for h in halves(w)]
        audios = [wav[int(round(off * sr)) : int(round((off + length) * sr))] for _, _, _, (off, length, _) in specs]
        started = time.monotonic()
        results = generate(prompt_text, audios, sr)
        spent += time.monotonic() - started
        if len(results) != len(specs):
            raise ValueError("backend returned an incomplete loop-guard batch")
        pending = []
        for w, r, depth in split:
            replaced.append({**w, "loop_reasons": r, "loop_depth": depth})
        for (parent, _, depth, (off, length, keep)), audio, res in zip(specs, audios, results, strict=True):
            child = {
                **res,
                "index": next_index,
                "parent_index": parent["index"],
                "loop_depth": depth + 1,
                "offset": off,
                "length": round(len(audio) / sr, 3),
                "truncated": res["generated_tokens"] >= max_new_tokens,
            }
            if keep is not None:
                child["keep"] = keep
            next_index += 1
            r = reasons(child, config)
            if r:
                pending.append((child, r, depth + 1))
            else:
                final.append((child, None, None))
    out = sorted((w for w, _, _ in final), key=lambda w: (w["offset"], w["index"]))
    record = {"replaced": replaced, "generate_s": round(spent, 2), "config": config.__dict__}
    return out, record
