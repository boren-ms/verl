"""Preserve V0D SC23 rows and per-row segment targets using SC4 B2 Silero VAD.

Only audio_path and random_segment_count change. No reference is filtered.
Seed missing from SC23 is deterministically derived from the unchanged row ID.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from prepare_sc4_silence_align import parse_window, process_group, summarize


def normalize(row):
    paths = row["audio_path"]
    parent = paths[0].rsplit("#", 1)[0]
    duration = float(row["audio_length"])

    def seconds(path):
        start, end = path.rsplit("#", 1)[1].split(":")

        def convert(value):
            return str(float(value[:-1]) * duration / 100) if value.endswith("%") else value

        return parent + "#" + convert(start) + ":" + convert(end)

    return dict(
        row,
        original_audio_path=parent,
        original_id=row["id"],
        random_segment_seed=int(hashlib.sha256(str(row["id"]).encode()).hexdigest()[:16], 16),
        audio_path=[seconds(p) for p in paths],
    )


def blank_counts(rows):
    counts = Counter()
    for row in rows:
        text = row.get("text", "")
        if not any(c.isalnum() for c in text):
            kind = "blank" if not text.strip() else "punctuation_only"
            counts[(kind, "single" if len(row["audio_path"]) == 1 else "multi")] += 1
    return {f"{a}_{b}": counts[(a, b)] for a in ("blank", "punctuation_only") for b in ("single", "multi")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit-groups", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats = {
        "params": {
            "min_pause_ms": 150,
            "min_seg_sec": 1,
            "target": "original per-row count",
            "onnx_sha256": hashlib.sha256(Path(args.onnx).read_bytes()).hexdigest(),
        }
    }
    for source in ("fl", "earnings", "fisher"):
        src = args.input_dir / f"{source}_sc23.jsonl"
        rows = [json.loads(line) for line in src.open()]
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            normalized = normalize(row)
            base, _, _ = parse_window(normalized["original_audio_path"], 0.0)
            groups[base].append((i, normalized))
        if args.limit_groups:
            groups = dict(list(groups.items())[: args.limit_groups])
        results, diagnostics = {}, {}
        with ProcessPoolExecutor(args.workers) as pool:
            futures = [
                pool.submit(process_group, base, group, args.onnx, 0, 0.150, 1.0) for base, group in groups.items()
            ]
            for n, future in enumerate(as_completed(futures), 1):
                _, output, _ = future.result()
                for i, new, diag in output:
                    results[i] = dict(
                        rows[i], audio_path=new["audio_path"], random_segment_count=new["random_segment_count"]
                    )
                    diagnostics[i] = diag
                if n % 2000 == 0:
                    print(source, n, "/", len(groups), flush=True)
        ordered = [results[i] for i in sorted(results)]
        dst = args.output_dir / f"{source}_sc23.jsonl"
        with dst.open("w") as f:
            for row in ordered:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        parents = defaultdict(list)
        for i, diag in diagnostics.items():
            parents[rows[i]["id"]].append(diag)
        summary = summarize(list(diagnostics.values()), parents)
        summary.update(
            input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
            output_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),
            original_blank_reference=blank_counts([rows[i] for i in sorted(results)]),
            new_blank_reference=blank_counts(ordered),
        )
        stats[source] = summary
        (args.output_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
        print(json.dumps({source: summary}), flush=True)


if __name__ == "__main__":
    main()
