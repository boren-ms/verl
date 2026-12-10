"""Derive OpenLong segment manifests from the canonical 30-second presegments.

The canonical ``OpenASR_long_seg_presegment_30s`` manifests hold one row per
segment, grouped by ``parent_audio_path`` and ordered by ``seg_start``. Two
diagnostic variants are built from them without touching references, prompts
or ZIP members; only the ``#start:end`` selector and segment metadata change:

* ``overlap``: every segment after the first starts ``overlap_seconds`` before
  the previous segment ends (clipped to the previous start and zero), so each
  contiguous pair shares exactly that much audio.  A start never moves back
  more than ``overlap_seconds``, so across a VAD gap g the overlap is
  max(0, seconds - g) and skipped audio is not added.  Ends are unchanged.
* ``merge``: consecutive presegments are greedily merged while the merged span
  (first start to last end) stays within ``max_seconds``.  Every new cut is one
  of the original cuts, so only the window length changes.

Usage::

    python -m recipe.phimm.tools.openlong_resegment --mode overlap --seconds 5 \
        --output-dir /tmp/overlap5 --publish-root az://.../overlap5s
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

INPUT_ROOT = "az://orngwus2cresco/data/boren/data/Evaluation/OpenASR_long_seg_presegment_30s"
CORPUS_GLOBS = {
    "earnings21": "earnings21/test-*/data_zip.jsonl",
    "earnings22": "earnings22/test-*/data_zip.jsonl",
    "coraal": "coraal/*/test-*/data_zip.jsonl",
}
EXPECTED_PARENTS = {"earnings21": 44, "earnings22": 125, "coraal": 271}


def split_selector(path):
    """Return (member, start, end) for ``member#start:end``."""
    member, _, span = path.rpartition("#")
    if not member or ":" not in span:
        raise ValueError(f"Expected a #start:end selector: {path!r}")
    start, end = (float(x) for x in span.split(":"))
    if not 0 <= start < end:
        raise ValueError(f"Invalid selector span: {path!r}")
    return member, start, end


def _fmt(x):
    # Same textual style as the canonical selectors (e.g. 25.62, 0.0).
    return repr(round(float(x), 6))


def group_parents(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["parent_audio_path"]].append(row)
    out = []
    for parent, items in groups.items():
        items.sort(key=lambda r: (float(r["seg_start"]), int(r["seg_index"])))
        members = {split_selector(r["audio_path"])[0] for r in items}
        if len(members) != 1:
            raise ValueError(f"Parent {parent} spans several ZIP members")
        if len({r["text"] for r in items}) != 1:
            raise ValueError(f"Parent {parent} has inconsistent references")
        if int(items[0]["n_segments"]) != len(items):
            raise ValueError(f"Parent {parent}: n_segments={items[0]['n_segments']} but {len(items)} rows")
        out.append(items)
    return out


def _segment_row(template, member, start, end, index, count):
    row = dict(template)
    row["audio_path"] = f"{member}#{_fmt(start)}:{_fmt(end)}"
    row["seg_start"] = round(float(start), 6)
    row["seg_end"] = round(float(end), 6)
    row["seg_index"] = index
    row["n_segments"] = count
    if "original_audio_path" in row:
        row["original_audio_path"] = f"{row['parent_audio_path']}#{_fmt(start)}:{_fmt(end)}"
    return row


def overlap_parent(items, seconds):
    """Extend each segment's start so it overlaps its predecessor by ``seconds``."""
    if not seconds > 0:
        raise ValueError("overlap seconds must be positive")
    spans = [split_selector(r["audio_path"]) for r in items]
    member = spans[0][0]
    out = []
    for i, (row, (_, start, end)) in enumerate(zip(items, spans, strict=True)):
        if i:
            _, prev_start, prev_end = spans[i - 1]
            # Never move back more than ``seconds``: across a VAD gap g the
            # overlap shrinks to max(0, seconds - g) instead of adding the gap.
            start = min(start, max(prev_end - seconds, start - seconds, prev_start, 0.0))
        out.append(_segment_row(row, member, start, end, i, len(items)))
    return out


def merge_parent(items, max_seconds):
    """Greedily merge consecutive presegments into windows of at most ``max_seconds``."""
    spans = [split_selector(r["audio_path"]) for r in items]
    member = spans[0][0]
    windows = []  # [first_index, start, end]
    for i, (_, start, end) in enumerate(spans):
        if windows and end - windows[-1][1] <= max_seconds and end >= windows[-1][2]:
            windows[-1][2] = end
        else:
            windows.append([i, start, end])
    return [
        _segment_row(items[first], member, start, end, k, len(windows))
        for k, (first, start, end) in enumerate(windows)
    ]


def transform(rows, mode, seconds):
    fn = overlap_parent if mode == "overlap" else merge_parent
    return [row for items in group_parents(rows) for row in fn(items, seconds)]


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def main(argv=None):
    import blobfile as bf

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=["overlap", "merge"], required=True)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--input-root", default=INPUT_ROOT)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--publish-root", default=None)
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"mode": args.mode, "seconds": args.seconds, "input_root": args.input_root, "corpora": {}, "files": []}
    for corpus, pattern in CORPUS_GLOBS.items():
        paths = sorted(bf.glob(f"{args.input_root}/{pattern}"))
        stats = defaultdict(float)
        for src in paths:
            raw = bf.BlobFile(src, "rb").read()
            rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
            new = transform(rows, args.mode, args.seconds)
            rel = src[len(args.input_root) + 1 :]
            data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new).encode()
            local = out_dir / rel
            local.parent.mkdir(parents=True, exist_ok=True)
            local.write_bytes(data)
            durations = [r["seg_end"] - r["seg_start"] for r in new]
            stats["parents"] += len({r["parent_audio_path"] for r in new})
            stats["input_segments"] += len(rows)
            stats["segments"] += len(new)
            stats["audio_seconds_decoded"] += sum(durations)
            stats["max_segment_seconds"] = max(stats["max_segment_seconds"], max(durations))
            summary["files"].append(
                {"source": src, "source_sha256": _sha(raw), "relative": rel, "sha256": _sha(data), "rows": len(new)}
            )
        if int(stats["parents"]) != EXPECTED_PARENTS[corpus]:
            raise SystemExit(f"{corpus}: expected {EXPECTED_PARENTS[corpus]} parents, got {stats['parents']}")
        summary["corpora"][corpus] = dict(stats)
    (out_dir / "preparation.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.publish_root:
        for item in summary["files"]:
            target = f"{args.publish_root}/{item['relative']}"
            bf.copy(str(out_dir / item["relative"]), target, overwrite=True)
            if _sha(bf.BlobFile(target, "rb").read()) != item["sha256"]:
                raise SystemExit(f"Readback mismatch: {target}")
        bf.copy(str(out_dir / "preparation.json"), f"{args.publish_root}/preparation.json", overwrite=True)
    print(json.dumps(summary["corpora"], indent=2))


if __name__ == "__main__":
    main()
