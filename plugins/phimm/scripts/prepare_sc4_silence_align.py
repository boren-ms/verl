"""Re-cut fixed SC4 training views so every cut lies in a VAD pause.

Reads the original ``random_sc2345_twice_min1s`` SC4 manifests and keeps every
row (same order, ids, text, replica and seed fields); only ``audio_path`` and
``random_segment_count`` change. Each parent window is scanned once with Silero
VAD (ONNX, 32 ms frames, hysteresis 0.5/0.35). Candidate cuts are midpoints of
internal non-speech runs of at least ``--min-pause-ms``. Up to ``k - 1`` cuts are
chosen at random (seeded by the row's ``random_segment_seed``) so every segment
is at least ``--min-seg-sec`` long; rows without enough candidates get fewer
segments instead of forced mid-speech cuts.

The script also measures the original random SC4 cuts against the same VAD and
writes per-source statistics to ``stats.json``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np

FRAME = 512  # samples at 16 kHz (32 ms)
CONTEXT = 64
SR = 16000
WINDOW_RE = re.compile(r"^(?P<base>.*?)#(?P<sel>[^#]*)$")


@lru_cache(maxsize=1)
def _session(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    opts.log_severity_level = 3
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def speech_probs(audio, onnx_path):
    """Return Silero speech probability per 32 ms frame (16 kHz mono input)."""
    session = _session(onnx_path)
    pad = (-len(audio)) % FRAME
    if pad:
        audio = np.pad(audio, (0, pad))
    state = np.zeros((2, 1, 128), dtype=np.float32)
    context = np.zeros((1, CONTEXT), dtype=np.float32)
    sr = np.array(SR, dtype=np.int64)
    probs = np.empty(len(audio) // FRAME, dtype=np.float32)
    for i in range(len(probs)):
        chunk = audio[None, i * FRAME : (i + 1) * FRAME]
        x = np.concatenate([context, chunk], axis=1)
        out, state = session.run(None, {"input": x, "state": state, "sr": sr})
        probs[i] = out[0, 0]
        context = x[:, -CONTEXT:]
    return probs


def silence_runs(probs, threshold=0.5, neg_threshold=0.35):
    """Return [(start_s, end_s)] non-speech runs using Silero-style hysteresis."""
    speech = False
    flags = np.empty(len(probs), dtype=bool)
    for i, p in enumerate(probs):
        if speech and p < neg_threshold:
            speech = False
        elif not speech and p >= threshold:
            speech = True
        flags[i] = speech
    runs, start = [], None
    for i, s in enumerate(flags):
        if not s and start is None:
            start = i
        elif s and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(flags)))
    step = FRAME / SR
    return [(a * step, b * step) for a, b in runs]


def parse_window(original_audio_path, duration):
    """Split the parent source into (base, window_start_s, window_end_s)."""
    match = WINDOW_RE.match(original_audio_path)
    if not match:
        return original_audio_path, 0.0, duration
    sel = match.group("sel")
    if sel == "0%:100%":
        return match.group("base"), 0.0, None
    start, _, end = sel.partition(":")
    if start.endswith("%") or end.endswith("%"):
        raise ValueError(f"Unsupported percentage window {sel!r}")
    return match.group("base"), float(start), float(end)


def window_pauses(runs, start, end, min_pause):
    """Internal pauses fully inside (start, end), relative to start."""
    pauses = []
    for a, b in runs:
        a, b = max(a, start), min(b, end)
        # Exclude leading/trailing silence touching the parent edges.
        if a <= start + 1e-6 or b >= end - 1e-6 or b - a < min_pause - 1e-9:
            continue
        pauses.append((a - start, b - start))
    return pauses


def choose_cuts(candidates, duration, k, min_seg, rng, tries=64):
    """Randomly choose up to k-1 cut times with every segment >= min_seg."""
    if k <= 1:
        return []
    valid = [c for c in candidates if min_seg <= c[0] <= duration - min_seg]
    best = []
    for _ in range(tries):
        order = valid[:]
        rng.shuffle(order)
        chosen = []
        for c in order:
            if all(abs(c[0] - o[0]) >= min_seg for o in chosen):
                chosen.append(c)
                if len(chosen) == k - 1:
                    break
        if len(chosen) > len(best):
            best = chosen
        if len(best) == k - 1:
            break
    # Earliest-first is a maximum-cardinality spacing selection; avoid a
    # random-search miss reducing SC23 segment targets unnecessarily.
    earliest = []
    for candidate in sorted(valid):
        if not earliest or candidate[0] - earliest[-1][0] >= min_seg:
            earliest.append(candidate)
            if len(earliest) == k - 1:
                break
    if len(earliest) > len(best):
        best = earliest
    return sorted(best)


def pause_at(time_s, pauses):
    for a, b in pauses:
        if a <= time_s <= b:
            return b - a
    return 0.0


def process_group(base, rows, onnx_path, k, min_pause, min_seg):
    from scipy.signal import resample_poly

    from recipe.phimm.utils.audio import load_raw_audio

    started = time.monotonic()
    audio, sr = load_raw_audio({"audio_path": base})
    audio = np.asarray(audio, dtype=np.float32)
    total = len(audio) / sr
    if sr != SR:
        g = math.gcd(sr, SR)
        audio = resample_poly(audio, SR // g, sr // g).astype(np.float32)
    runs = silence_runs(speech_probs(audio, onnx_path))
    out = []
    for index, row in rows:
        target_k = k or len(row["audio_path"])
        base_, ws, we = parse_window(row["original_audio_path"], total)
        if base_ != base:
            raise ValueError(f"VAD base {base!r} differs from parent base {base_!r}")
        if we is None:
            we = total
        if not 0 <= ws < we <= total + 1 / SR:
            raise ValueError(f"Parent window {(ws, we)} outside audio duration {total}")
        duration = we - ws
        pauses = window_pauses(runs, ws, we, min_pause)
        candidates = [((a + b) / 2, b - a) for a, b in pauses]
        rng = random.Random(int(row["random_segment_seed"]) ^ 0x5113CE)
        cuts = choose_cuts(candidates, duration, target_k, min_seg, rng)
        bounds = [0.0] + [c[0] for c in cuts]
        paths = [f"{row['original_audio_path']}#{bounds[i]:.6g}:{bounds[i + 1]:.6g}" for i in range(len(cuts))]
        paths.append(f"{row['original_audio_path']}#{bounds[-1]:.6g}:")
        old_cuts = [float(p.rsplit("#", 1)[1].split(":")[0]) for p in row["audio_path"][1:]]
        new = dict(row)
        new["audio_path"] = paths
        new["random_segment_count"] = len(paths)
        new["random_segment_short_fallback"] = len(paths) < target_k
        new["silence_cut_pause_ms"] = json.dumps([round(c[1] * 1000) for c in cuts])
        new["silence_candidate_count"] = len(candidates)
        diag = {
            "duration": duration,
            "candidates": len(candidates),
            "new_pause_ms": [c[1] * 1000 for c in cuts],
            "new_seg_dur": [b - a for a, b in zip([*bounds], [*bounds[1:], duration], strict=True)],
            "old_count": len(row["audio_path"]),
            "old_pause_ms": [pause_at(t, [(a, b) for a, b in pauses_all(runs, ws, we)]) * 1000 for t in old_cuts],
            "old_seg_dur": [b - a for a, b in zip([0.0, *old_cuts], [*old_cuts, duration], strict=True)],
            "audio_length_delta": duration - float(row.get("audio_length", duration)),
        }
        out.append((index, new, diag))
    return base, out, time.monotonic() - started


def pauses_all(runs, start, end):
    """All non-speech runs clipped to the window, relative to start (for diagnostics)."""
    res = []
    for a, b in runs:
        a, b = max(a, start), min(b, end)
        if b > a:
            res.append((a - start, b - start))
    return res


def pct(values, qs=(10, 25, 50, 75, 90)):
    if not values:
        return {}
    arr = np.asarray(values, dtype=float)
    return {f"p{q}": round(float(np.percentile(arr, q)), 4) for q in qs} | {
        "mean": round(float(arr.mean()), 4),
        "n": len(values),
    }


def hist(values, edges):
    counts = Counter()
    for v in values:
        for lo, hi in zip(edges, edges[1:], strict=False):
            if lo <= v < hi:
                counts[f"[{lo},{hi})"] += 1
                break
    return {f"[{lo},{hi})": counts.get(f"[{lo},{hi})", 0) for lo, hi in zip(edges, edges[1:], strict=False)}


def summarize(diags, rows_by_parent):
    new_counts = Counter(len(d["new_seg_dur"]) for d in diags)
    old_counts = Counter(d["old_count"] for d in diags)
    new_pause = [p for d in diags for p in d["new_pause_ms"]]
    old_pause = [p for d in diags for p in d["old_pause_ms"]]
    new_seg = [s for d in diags for s in d["new_seg_dur"]]
    old_seg = [s for d in diags for s in d["old_seg_dur"]]
    edges = [0, 1, 100, 150, 200, 300, 500, 1000, 2000, 1e9]
    parent_min = {}
    for parent, ds in rows_by_parent.items():
        parent_min[parent] = min(len(d["new_seg_dur"]) for d in ds)
    return {
        "rows": len(diags),
        "parents": len(rows_by_parent),
        "new_segment_count_rows": dict(sorted(new_counts.items())),
        "old_segment_count_rows": dict(sorted(old_counts.items())),
        "new_mean_segments": round(sum(k * v for k, v in new_counts.items()) / len(diags), 4),
        "old_mean_segments": round(sum(k * v for k, v in old_counts.items()) / len(diags), 4),
        "rows_lt4": sum(v for k, v in new_counts.items() if k < 4),
        "parents_with_any_view_lt4": sum(1 for v in parent_min.values() if v < 4),
        "parent_min_segment_count": dict(sorted(Counter(parent_min.values()).items())),
        "candidate_count": pct([d["candidates"] for d in diags]),
        "new_cut_pause_ms": pct(new_pause) | {"hist": hist(new_pause, edges)},
        "old_cut_pause_ms": pct(old_pause) | {"hist": hist(old_pause, edges)},
        "old_cuts_in_pause_ge150_frac": round(sum(p >= 150 for p in old_pause) / max(len(old_pause), 1), 4),
        "old_cuts_in_any_nonspeech_frac": round(sum(p > 0 for p in old_pause) / max(len(old_pause), 1), 4),
        "new_cuts_in_pause_ge150_frac": round(sum(p >= 150 - 1e-6 for p in new_pause) / max(len(new_pause), 1), 4),
        "new_seg_sec": pct(new_seg) | {"lt3s_frac": round(sum(s < 3 for s in new_seg) / max(len(new_seg), 1), 4)},
        "old_seg_sec": pct(old_seg) | {"lt3s_frac": round(sum(s < 3 for s in old_seg) / max(len(old_seg), 1), 4)},
        "max_abs_audio_length_delta": round(max(abs(d["audio_length_delta"]) for d in diags), 4),
    }


def run_source(src, out_dir, args):
    rows = [json.loads(line) for line in gzip.open(src, "rt")]
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        base, _, _ = parse_window(row["original_audio_path"], 0.0)
        groups[base].append((index, row))
    if args.limit_groups:
        keep = sorted(groups)[: args.limit_groups]
        groups = {k: groups[k] for k in keep}
    results, diags, failures = {}, {}, []
    started = time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(process_group, base, grp, args.onnx, args.k, args.min_pause_ms / 1000, args.min_seg_sec): base
            for base, grp in groups.items()
        }
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                _, out, _ = fut.result()
            except Exception as exc:  # noqa: BLE001
                failures.append({"base": futures[fut], "error": repr(exc)[:500]})
                continue
            for index, new, diag in out:
                results[index], diags[index] = new, diag
            if n % 2000 == 0:
                print(f"{src.name}: {n}/{len(groups)} groups, {time.monotonic() - started:.0f}s", flush=True)
    if failures:
        (out_dir / f"{src.name}.failures.json").write_text(json.dumps(failures, indent=1))
        raise RuntimeError(f"{src.name}: {len(failures)} audio groups failed; see failures.json")
    dst = out_dir / src.name.replace("_sc4_2x", "_sc4sil_2x")
    with gzip.open(dst, "wt") as f:
        for index in sorted(results):
            f.write(json.dumps(results[index], ensure_ascii=False) + "\n")
    by_parent = defaultdict(list)
    for index, d in diags.items():
        by_parent[rows[index]["original_id"]].append(d)
    stats = summarize([diags[i] for i in sorted(diags)], by_parent)
    stats["seconds"] = round(time.monotonic() - started, 1)
    stats["sha256"] = hashlib.sha256(dst.read_bytes()).hexdigest()
    stats["input"] = str(src)
    stats["output"] = dst.name
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--onnx", required=True, help="Silero VAD silero_vad.onnx path")
    parser.add_argument("--sources", default="earnings,fl,fisher")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--min-pause-ms", type=float, default=150)
    parser.add_argument("--min-seg-sec", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit-groups", type=int, default=0, help="Debug: process only the first N audio files")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats = {
        "params": {
            "vad": "silero_vad.onnx (16 kHz, 32 ms frames, threshold 0.5 / neg 0.35)",
            "onnx_sha256": hashlib.sha256(Path(args.onnx).read_bytes()).hexdigest(),
            "k": args.k,
            "min_pause_ms": args.min_pause_ms,
            "min_seg_sec": args.min_seg_sec,
        }
    }
    for name in args.sources.split(","):
        src = args.input_dir / f"{name}_sc4_2x.jsonl.gz"
        stats[name] = run_source(src, args.output_dir, args)
        print(json.dumps({name: stats[name]}, indent=1), flush=True)
        (args.output_dir / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")


if __name__ == "__main__":
    main()
