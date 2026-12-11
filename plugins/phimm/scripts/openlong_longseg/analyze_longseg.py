"""Score OpenLong runs per full parent and break errors down for segmentation studies.

Each input is a ``val_data_gen`` directory holding ``<source>/0.jsonl`` rows from
``recipe.phimm.main_asr_eval`` (one row per complete parent with raw segment
outputs in ``asr_detail``). Scoring reuses ``get_hyp_text`` and
``measure_openasr_en_wer`` exactly as ``openasr_en_eval`` does, and checks the
recomputed error count against the stored one.

Outputs (under ``--output-dir``):
  summary.json / summary.csv       corpus WER with sub/del/ins per run and source
  parents.csv                      per-parent counts, segment statistics and flags
  segments.csv                     per-segment duration, tokens, truncation, attributed errors
  buckets.csv                      WER by segment-duration bucket (alignment attribution)

Segment attribution aligns the normalized parent reference with the
concatenation of separately normalized segment hypotheses (Levenshtein, no
compound merging); deletions go to the segment of the previous hypothesis word.
It is only used for duration buckets and is reported separately from the
official counts.

Usage:
  python analyze_longseg.py --run baseline=/data/base/val_data_gen:512 \\
      --run svad60=/data/l60/val_data_gen:1024 --tokenizer tokenizer.json --output-dir out
"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

SOURCES = ("earnings21", "earnings22", "coraal")
BUCKETS = (0, 5, 10, 20, 30, 45, 60, 90, 120.001)


def segment_bounds(segment):
    path = segment["audio_path"]
    start, end = path.rsplit("#", 1)[1].split(":")
    return float(start), float(end)


def bucket_name(duration):
    for low, high in zip(BUCKETS, BUCKETS[1:], strict=False):
        if low <= duration < high:
            return f"[{low:g},{min(high, 120):g})" if high < 120 else f"[{low:g},120]"
    return ">120"


def attribute(ref_words, segment_words):
    """Return per-segment (sub, del, ins, ref) counts from a full-parent alignment."""
    from kaldialign import align

    hyp, owner = [], []
    for index, words in enumerate(segment_words):
        hyp.extend(words)
        owner.extend([index] * len(words))
    counts = [[0, 0, 0, 0] for _ in segment_words]
    eps = "∅"
    current = 0
    h = 0
    for r, w in align(ref_words, hyp, eps):
        if w != eps:
            current = owner[h]
            h += 1
        if r == eps:
            counts[current][2] += 1
            continue
        counts[current][3] += 1
        if w == eps:
            counts[current][1] += 1
        elif r != w:
            counts[current][0] += 1
    return counts


_TOKENIZER = None


def _init_worker(tokenizer_path):
    global _TOKENIZER
    from tokenizers import Tokenizer

    _TOKENIZER = Tokenizer.from_file(str(tokenizer_path))


def score_parent(task):
    """Score one parent row; returns (parent_row, segment_rows, result)."""
    from recipe.phimm.reward.asr_eval import _hf_english_normalizer, measure_openasr_en_wer
    from recipe.phimm.reward.asr_response import get_hyp_text

    label, source, limit, line = task
    row = json.loads(line)
    detail = json.loads(row["asr_detail"])
    outputs = detail["segment_outputs"]
    segments = detail["asr_segments"]
    if len(outputs) != len(segments):
        raise ValueError(f"{label}/{source}: segment/output count mismatch")
    reference = detail["reward_model"]["ground_truth"]
    hyp = get_hyp_text(outputs, version=2609)
    result = measure_openasr_en_wer(hyp, reference)
    if result["n_err"] != row["n_err"] or result["n_ref"] != row["n_ref"]:
        raise ValueError(f"{label}/{source}: recomputed counts differ from stored row")
    parent = (detail.get("extra_info") or {}).get("parent_audio_path") or detail.get("parent_audio_path")
    bounds = [segment_bounds(s) for s in segments]
    durations = [e - s for s, e in bounds]
    tokens = [len(_TOKENIZER.encode(text, add_special_tokens=False).ids) for text in outputs]
    texts = [get_hyp_text([text], version=2609) for text in outputs]
    truncated = [n >= limit - 2 for n in tokens]
    empty = [not t.strip() for t in texts]
    ref_words = result["normalized_ref"].split()
    seg_words = [_hf_english_normalizer(t.strip()).split() for t in texts]
    attributed = attribute(ref_words, seg_words)
    segment_rows = []
    for i, (duration, n_tok, trunc, emp, counts) in enumerate(
        zip(durations, tokens, truncated, empty, attributed, strict=True)
    ):
        segment_rows.append(
            {
                "run": label,
                "source": source,
                "parent": parent,
                "index": i,
                "start": bounds[i][0],
                "end": bounds[i][1],
                "duration": round(duration, 3),
                "tokens": n_tok,
                "truncated": int(trunc),
                "empty": int(emp),
                "sub": counts[0],
                "del": counts[1],
                "ins": counts[2],
                "ref": counts[3],
            }
        )
    overlap = sum(max(0.0, bounds[i][1] - bounds[i + 1][0]) for i in range(len(bounds) - 1))
    parent_row = {
        "run": label,
        "source": source,
        "parent": parent,
        "segments": len(bounds),
        "mean_seg_s": round(sum(durations) / len(durations), 3),
        "max_seg_s": round(max(durations), 3),
        "overlap_s": round(overlap, 3),
        "truncated_segments": sum(truncated),
        "empty_segments": sum(empty),
        "sub": result["n_sub"],
        "del": result["n_del"],
        "ins": result["n_ins"],
        "err": result["n_err"],
        "ref": result["n_ref"],
        "wer": result["n_err"] / result["n_ref"],
        "ins_rate": result["n_ins"] / result["n_ref"],
        "hyp_words": len(result["normalized_hyp"].split()),
    }
    return parent_row, segment_rows


def analyze(runs, tokenizer_path, output_dir, workers=1):
    import multiprocessing as mp

    output_dir.mkdir(parents=True, exist_ok=True)
    summary, parent_rows, segment_rows = [], [], []
    bucket_totals = defaultdict(lambda: [0, 0, 0, 0, 0, 0])  # sub del ins ref segments seconds
    pool = mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(tokenizer_path,))
    for label, (root, limit) in runs.items():
        for source in SOURCES:
            path = Path(root) / source / "0.jsonl"
            if not path.exists():
                continue
            totals = defaultdict(int)
            tasks = [(label, source, limit, line) for line in path.open() if line.strip()]
            for parent_row, rows in pool.imap(score_parent, tasks, chunksize=1):
                parent_rows.append(parent_row)
                segment_rows.extend(rows)
                for seg in rows:
                    bucket = bucket_totals[(label, bucket_name(seg["duration"]))]
                    for k, key in enumerate(("sub", "del", "ins", "ref")):
                        bucket[k] += seg[key]
                    bucket[4] += 1
                    bucket[5] += seg["duration"]
                for key in ("sub", "del", "ins", "err", "ref"):
                    totals["n_" + key] += parent_row[key]
                totals["parents"] += 1
                totals["segments"] += parent_row["segments"]
                totals["truncated"] += parent_row["truncated_segments"]
                totals["empty"] += parent_row["empty_segments"]
                totals["seconds"] += sum(seg["duration"] for seg in rows)
                totals["max_seg_s"] = max(totals["max_seg_s"], parent_row["max_seg_s"])
            n_ref = totals["n_ref"]
            summary.append(
                {
                    "run": label,
                    "source": source,
                    "parents": totals["parents"],
                    "segments": totals["segments"],
                    "mean_seg_s": totals["seconds"] / totals["segments"],
                    "max_seg_s": totals["max_seg_s"],
                    "wer": totals["n_err"] / n_ref,
                    "sub": totals["n_sub"] / n_ref,
                    "del": totals["n_del"] / n_ref,
                    "ins": totals["n_ins"] / n_ref,
                    "n_err": totals["n_err"],
                    "n_ref": n_ref,
                    "truncation_rate": totals["truncated"] / totals["segments"],
                    "truncated_segments": totals["truncated"],
                    "empty_rate": totals["empty"] / totals["segments"],
                    "empty_segments": totals["empty"],
                    "response_limit": limit,
                }
            )
    # Equal-weight OpenLong macro over the three corpora when all are present.
    for label in runs:
        items = [s for s in summary if s["run"] == label]
        if {s["source"] for s in items} == set(SOURCES):
            macro = {"run": label, "source": "OpenLong"}
            for key in ("wer", "sub", "del", "ins", "truncation_rate", "empty_rate"):
                macro[key] = math.fsum(s[key] for s in items) / 3
            for key in ("parents", "segments", "n_err", "n_ref", "truncated_segments", "empty_segments"):
                macro[key] = sum(s[key] for s in items)
            macro["mean_seg_s"] = math.fsum(s["mean_seg_s"] * s["segments"] for s in items) / macro["segments"]
            macro["max_seg_s"] = max(s["max_seg_s"] for s in items)
            macro["response_limit"] = runs[label][1]
            summary.append(macro)
    buckets = []
    for (label, name), (sub, dele, ins, ref, count, seconds) in sorted(bucket_totals.items()):
        buckets.append(
            {
                "run": label,
                "bucket_s": name,
                "segments": count,
                "audio_hours": seconds / 3600,
                "ref_words": ref,
                "wer": (sub + dele + ins) / ref if ref else None,
                "sub": sub / ref if ref else None,
                "del": dele / ref if ref else None,
                "ins": ins / ref if ref else None,
            }
        )
    pool.close()
    pool.join()
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    for name, rows in (
        ("summary.csv", summary),
        ("parents.csv", parent_rows),
        ("segments.csv", segment_rows),
        ("buckets.csv", buckets),
    ):
        if not rows:
            continue
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (output_dir / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", required=True, help="label=val_data_gen_dir:response_limit")
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--workers", default=8, type=int)
    args = parser.parse_args()
    runs = {}
    for spec in args.run:
        label, rest = spec.split("=", 1)
        root, limit = rest.rsplit(":", 1)
        runs[label] = (root, int(limit))
    for row in analyze(runs, args.tokenizer, args.output_dir, args.workers):
        print(
            f"{row['run']:>12} {row['source']:>10} WER {100 * row['wer']:.3f} "
            f"(S {100 * row['sub']:.2f} D {100 * row['del']:.2f} I {100 * row['ins']:.2f}) "
            f"segs {row['segments']} trunc {row['truncated_segments']} empty {row['empty_segments']}"
        )


if __name__ == "__main__":
    main()
