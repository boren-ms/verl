"""Remote CPU-only export of long-window v2 rows (600 s windows, one input each) and a receipt.

The sessions are exactly the ones of the frozen P3v3 trajectories (legacy input SHA256
prefix 12fe2ddf: AMI train 137, AliMeeting train 209, AISHELL-4 train 191), so the
session isolation of the v2 data is unchanged. Each session is cut from 0 s into
non-overlapping 600 s windows; a remainder shorter than 300 s joins the previous window
(at most 900 s). Rows follow ``rl_data.session_rows`` (v2 reference rule, string audio_path).
With ``--tokenizer`` the receipt also reports the token counts of each row's ``text``.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from export import load_sessions
from vibevoice_asr.moss.rl_data import open_text, session_rows

LEGACY_SHA_PREFIX = "12fe2ddf"
EXPECTED_SESSIONS = {"ami_train": 137, "alimeeting_train": 209, "aishell4_train": 191}


def quantiles(values):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return {}
    points = {"min": 0, "p10": 10, "p50": 50, "p90": 90, "p99": 99, "max": 100}
    return {name: round(float(np.percentile(values, q)), 3) for name, q in points.items()} | {
        "mean": round(float(values.mean()), 3)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--window-seconds", type=float, default=600.0)
    parser.add_argument("--min-tail-seconds", type=float, default=300.0)
    parser.add_argument("--tokenizer", help="MOSS model directory for reference-text token counts")
    args = parser.parse_args()
    root = args.root.rstrip("/")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    sessions = load_sessions(root)
    used, input_digest = set(), hashlib.sha256()
    with open_text(root + "/traj/p3v3_train.jsonl") as stream:
        for line in stream:
            input_digest.update(line.encode("utf-8"))
            if line.strip():
                row = json.loads(line)
                used.add((row["data_source"], row["session"]))
    if not input_digest.hexdigest().startswith(LEGACY_SHA_PREFIX):
        raise ValueError("Frozen legacy input verification failed")
    if Counter(source for source, _ in used) != Counter(EXPECTED_SESSIONS):
        raise ValueError(f"Unexpected training sessions: {Counter(source for source, _ in used)}")
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    digest, rows_by_source, seconds_by_source = hashlib.sha256(), Counter(), Counter()
    durations, speakers, token_counts = defaultdict(list), defaultdict(list), defaultdict(list)
    target_path = output / "train.win600.v2.jsonl"
    with open_text(target_path, "w") as target:
        for source, session_id in sorted(used):
            for row in session_rows(
                source,
                session_id,
                sessions[(source, session_id)],
                window_s=args.window_seconds,
                min_tail_s=args.min_tail_seconds,
            ):
                payload = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                target.write(payload)
                digest.update(payload.encode("utf-8"))
                length = row["audio_length"]
                visible = {s["speaker"] for s in row["segments"] if 0 <= (s["start"] + s["end"]) / 2 < length}
                for key in (source, "all"):
                    durations[key].append(length)
                    speakers[key].append(len(visible))
                    if tokenizer is not None:
                        token_counts[key].append(len(tokenizer.encode(row["text"], add_special_tokens=False)))
                rows_by_source[source] += 1
                seconds_by_source[source] += length
    receipt = {
        "input_sha256": input_digest.hexdigest(),
        "sha256": digest.hexdigest(),
        "rows": sum(rows_by_source.values()),
        "sessions_by_source": dict(Counter(source for source, _ in used)),
        "rows_by_source": dict(rows_by_source),
        "hours_by_source": {key: round(value / 3600, 3) for key, value in seconds_by_source.items()},
        "window_seconds": args.window_seconds,
        "min_tail_seconds": args.min_tail_seconds,
        "duration_s": {key: quantiles(value) for key, value in durations.items()},
        "duration_bins": {
            key: dict(
                Counter(
                    "<300" if d < 300 else "300-600" if d < 600 - 1e-6 else "600" if d < 600 + 1e-6 else ">600"
                    for d in value
                )
            )
            for key, value in durations.items()
        },
        "speakers_per_row": {key: dict(sorted(Counter(value).items())) for key, value in speakers.items()},
        "text_tokens": {key: quantiles(value) for key, value in token_counts.items()},
        "output": str(target_path),
    }
    (output / "export-receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
