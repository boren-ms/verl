"""Cut quartr_b2_2nd33_lf10m parents into shorter K-segment parents for the segment-count sweep.

Each 10-minute row was trained as one parent split by random_split into n in [20, 30]
segments (seed 42 + row index). For a target K, a row becomes m = max(1, floor(n / K + 0.5))
sub-parents of about equal duration, so random_split count [K, K] keeps segments near the
original length. Cuts sit only at timestamped transcription-segment boundaries (midpoint of
the gap), and the reference is cut at the matching space, so the sub-parent texts joined by
one space equal the original text verbatim. Audio is the parent locator plus a seconds range.

Usage: python prepare_quartr_b2_lf_kparents.py --input lf10m.jsonl --transcripts DIR --k 10 --output out.jsonl
(DIR holds <chunk>.transcription files from each row's audio_path directory.)
"""

import argparse
import bisect
import difflib
import json
import random
import re
from pathlib import Path


def read_segments(path):
    raw = Path(path).read_bytes()
    text = raw[raw.index(b"[") :].decode()
    return [(float(a), float(b), t) for a, b, t in re.findall(r"\[([\d.]+) ([\d.]+)\] ?(.*)", text)]


def clean(text):
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return re.sub(r" ([,.?!;:])", r"\1", text)


def segment_starts(segments, text):
    """Map each transcription segment start to a character offset in the original text."""
    pieces = [clean(t) for _, _, t in segments]
    joined, starts = "", []
    for piece in pieces:
        if joined and piece:
            joined += " "
        starts.append(len(joined))
        joined += piece
    if joined == text:
        return starts
    matcher = difflib.SequenceMatcher(None, joined, text, autojunk=False)
    blocks = matcher.get_matching_blocks()
    mapped = []
    for offset in starts:
        block = next((b for b in blocks if b.a <= offset < b.a + b.size), None)
        mapped.append(None if block is None else block.b + offset - block.a)
    return mapped


def split_row(row, index, segments, k, count=(20, 30), seed=42):
    rng = random.Random(seed + index)
    n = rng.randint(*count)  # the original random_split draw for this row
    m = max(1, int(n / k + 0.5))
    duration = row["audio_length"]
    text = row["text"]
    starts = segment_starts(segments, text)
    # Candidate cuts: before segment j (j >= 1) at the gap midpoint, at a space in the text.
    candidates = []
    for j in range(1, len(segments)):
        offset = starts[j]
        if offset is None or offset == 0 or offset >= len(text) or text[offset - 1] != " ":
            continue
        candidates.append(((segments[j - 1][1] + segments[j][0]) / 2, offset))
    times = [c[0] for c in candidates]
    chosen = []
    for q in range(1, m):
        target = duration * q / m
        i = bisect.bisect_left(times, target)
        best = min((c for c in candidates[max(0, i - 1) : i + 1]), key=lambda c: abs(c[0] - target), default=None)
        if best is not None and (not chosen or best[0] > chosen[-1][0]):
            chosen.append(best)
    bounds = [(0.0, 0)] + chosen + [(None, len(text) + 1)]
    parts = []
    for p, ((t0, c0), (t1, c1)) in enumerate(zip(bounds, bounds[1:], strict=False)):
        part_text = text[c0 : c1 - 1]
        end = "" if t1 is None else f"{t1:.3f}"
        parts.append(
            {
                **row,
                "id": f"{row['id']}_k{k}p{p}",
                "audio_path": f"{row['audio_path']}#{t0:.3f}:{end}",
                "audio_length": round((duration if t1 is None else t1) - t0, 3),
                "text": part_text,
                "parent_id": row["id"],
            }
        )
    assert " ".join(part["text"] for part in parts) == text, row["id"]
    return parts, n, m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--transcripts", required=True)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in open(args.input)]
    out, stats = [], []
    for index, row in enumerate(rows):
        chunk = row["audio_path"].rsplit("/", 1)[1].split(".audio", 1)[0]
        parts, n, m = split_row(row, index, read_segments(Path(args.transcripts) / f"{chunk}.transcription"), args.k)
        out.extend(parts)
        stats.append({"id": row["id"], "n_rs2030": n, "m_target": m, "m": len(parts)})
    with open(args.output, "w") as f:
        for part in out:
            f.write(json.dumps(part, ensure_ascii=False) + "\n")
    lengths = sorted(p["audio_length"] for p in out)
    print(
        json.dumps(
            {
                "k": args.k,
                "parents_in": len(rows),
                "parents_out": len(out),
                "rows_short_of_target": sum(s["m"] < s["m_target"] for s in stats),
                "parent_seconds_min_median_max": [lengths[0], lengths[len(lengths) // 2], lengths[-1]],
                "segment_seconds_mean": sum(lengths) / len(lengths) / args.k,
                "text_verbatim": True,
            }
        )
    )


if __name__ == "__main__":
    main()
