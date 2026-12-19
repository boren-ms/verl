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

``python -m vibevoice_asr.moss.loop_guard`` applies the same guard after the fact to saved M1
``details.raw.jsonl`` rows (only flagged windows are decoded again, with the saved vLLM settings).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from .format import has_loop

TIMESTAMP_RE = re.compile(r"\[(\d+(?:\.\d+)?)\]")


@dataclass(frozen=True)
class GuardConfig:
    max_tokens_per_s: float = 30.0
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="Apply the loop guard to saved M1 window_decode outputs")
    parser.add_argument("--raw", nargs="+", type=Path, required=True, help="details.raw.jsonl files of one run")
    parser.add_argument("--config", type=Path, required=True, help="a config.<pid>.json of the same decode")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-tokens-per-s", type=float, default=GuardConfig.max_tokens_per_s)
    parser.add_argument("--stall-chars", type=int, default=GuardConfig.stall_chars)
    parser.add_argument("--min-seconds", type=float, default=GuardConfig.min_seconds)
    parser.add_argument("--max-depth", type=int, default=GuardConfig.max_depth)
    args = parser.parse_args(argv)
    import moss_transcribe_diarize.inference_utils as iu

    from .window_decode import VllmBackend

    saved = json.loads(args.config.read_text())
    if saved["mode"] != "m1" or saved.get("backend") != "vllm":
        raise ValueError("expected a saved vLLM M1 configuration")
    config = GuardConfig(args.max_tokens_per_s, args.stall_chars, args.min_seconds, args.max_depth)
    rows = [json.loads(line) for path in args.raw for line in path.read_text().splitlines() if line.strip()]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate recording IDs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    backend = None
    with args.output.open("x") as output:
        for row in rows:
            if "loop_guard" in row:
                raise ValueError(f"{row['id']} already went through the loop guard")
            record = {"replaced": [], "generate_s": 0.0, "config": config.__dict__}
            if any(reasons(w, config) for w in row["windows"]):
                if backend is None:
                    backend = VllmBackend(
                        args.model,
                        max_model_len=saved["max_model_len"],
                        gpu_memory_utilization=saved["gpu_memory_utilization"],
                        max_new_tokens=saved["max_new_tokens"],
                        seed=saved["seed"],
                    )
                sr = saved["sampling_rate"]
                wav = iu.load_audio_item(row["audio_path"], sampling_rate=sr)
                windows, record = guard_windows(
                    row["windows"],
                    wav,
                    sr,
                    backend.generate,
                    prompt_text=saved["prompt_text"],
                    max_new_tokens=saved["max_new_tokens"],
                    config=config,
                )
                row = {**row, "windows": windows, "generate_s": row["generate_s"] + record["generate_s"]}
                print("GUARDED", row["id"], [(r["index"], r["loop_reasons"]) for r in record["replaced"]], flush=True)
            output.write(json.dumps({**row, "loop_guard": record}, ensure_ascii=False) + "\n")
            output.flush()


if __name__ == "__main__":
    main()
