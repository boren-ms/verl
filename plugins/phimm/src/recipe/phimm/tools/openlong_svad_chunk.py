"""Re-segment complete OpenLong recordings with Smart VAD at several length caps.

The canonical OpenLong evaluation (``OpenASR_long_seg_presegment_30s``) was cut
by the former ``recipe.phimm.data.dataset.svad_explode`` with ``SVadChunker``
defaults, ``max_len_sec=30`` and ``min_seg_sec=0.1``. This tool reproduces that
exact segmentation for any cap: VAD speech probabilities and silence points are
computed once per recording, then ``SVadChunker``'s greedy ``vad-v1`` buffering
runs once per cap. Only the cap changes between outputs; the 1 s leading and
trailing collars (adjacent segments may overlap by up to about 1 s), the 5 s
long-silence rejection and the fixed-window fallback for one VAD region longer
than the cap are all retained, as in the canonical data.

Each output row is one complete recording with its exact full-parent reference
and an ordered list of existing ZIP-member time selectors; no audio is copied.
"""

import argparse
import gzip
import hashlib
import json
import math
import multiprocessing as mp
from functools import lru_cache
from pathlib import Path

import blobfile as bf
import yaml

INPUT_ROOT = "az://orngwus2cresco/data/boren/data/Evaluation/OpenLong_reference_text_consensus_v2"
EXPECTED_PARENTS = {"earnings21": 44, "earnings22": 125, "coraal": 271}
MIN_SEG_SEC = 0.1
SAMPLE_RATE = 16000


@lru_cache(maxsize=1)
def _chunker():
    from recipe.phimm.utils.svad.svad import SVadChunker

    # max_len_sec is replaced per cap; every other setting keeps its default.
    return SVadChunker(max_len_sec=30.0)


def svad_spans(audio, sr, caps):
    """Return ``{cap: [(start_s, end_s), ...]}`` matching ``SVadChunker(cap).chunk``.

    The second element per cap counts segments produced by the fixed-window
    fallback (a buffered span longer than the cap with no usable silence point).
    """
    import numpy as np

    chunker = _chunker()
    if sr != SAMPLE_RATE or audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Expected finite, non-empty 16 kHz mono audio")
    points = None
    result = {}
    for cap in caps:
        if len(audio) <= cap * sr:
            result[cap] = ([(0, len(audio) / sr)], 0)
            continue
        if points is None:
            features = chunker._get_vad_audio_features_view(audio, sr)
            probabilities = [x[1] for x in chunker._run_sequence_batched_vad(chunker.seq_session, features)]
            if chunker.smooth_probs:
                probabilities = chunker._moving_average(probabilities, chunker.smooth_window)
            points = chunker._mark_silence_points(probabilities)
        chunker.max_segment_len = int(cap * 100)
        forced = 0
        original_split = chunker._split_with_fixed_window

        def counting_split(start, end, _split=original_split):
            nonlocal forced
            pieces = _split(start, end)
            forced += len(pieces)
            return pieces

        chunker._split_with_fixed_window = counting_split
        try:
            frames = chunker._greedy_buffer_segments(points)
        finally:
            chunker._split_with_fixed_window = original_split
        chunker._assert_monotonic(frames)
        step = chunker.step_ms / 1000
        result[cap] = ([(x[0] * step, (x[1] - 1) * step) for x in frames], forced)
    return result


def segment_parent(parent, caps):
    """Return ``{cap: row}`` for one canonical OpenLong parent row."""
    import numpy as np

    from recipe.phimm.utils.audio import load_raw_audio, resample_audio, sf_read

    paths = parent.get("audio_path")
    if not isinstance(paths, list) or not paths or any(not isinstance(path, str) for path in paths):
        raise ValueError("Expected canonical parent rows with a list of ZIP audio selectors")
    members = {path.rsplit("#", 1)[0] for path in paths}
    if len(members) != 1:
        raise ValueError("All canonical segments must reference the same complete ZIP member")
    member = members.pop()
    try:
        audio, sr = load_raw_audio({"audio_path": member})
    finally:
        sf_read.cache_clear()
    audio = np.asarray(audio, dtype=np.float32)
    duration = len(audio) / sr
    if sr != SAMPLE_RATE:
        audio, sr = resample_audio(audio, sr, SAMPLE_RATE)
    spans = svad_spans(audio, sr, caps)
    rows = {}
    for cap in caps:
        kept = [(s, e) for s, e in spans[cap][0] if e - s >= MIN_SEG_SEC]
        fallback = not kept
        if fallback:
            kept = [(i * cap, min((i + 1) * cap, duration)) for i in range(math.ceil(duration / cap))]
        bounds = [(round(float(s), 3), round(float(e), 3)) for s, e in kept]
        row = {key: parent[key] for key in ("id", "dataset", "language") if key in parent}
        row.update(
            text=parent["text"],
            parent_audio_path=parent["parent_audio_path"],
            reference_scope="parent",
            sampling_rate=parent.get("sampling_rate", SAMPLE_RATE),
            duration=duration,
            audio_length_s=duration,
            seg_start=0.0,
            seg_end=duration,
            chunking_method="svad_fixed_fallback" if fallback else "svad",
            chunk_length_seconds=cap,
            svad_bounds=[list(b) for b in bounds],
            svad_forced_splits=spans[cap][1],
            audio_path=[f"{member}#{s}:{e}" for s, e in bounds],
        )
        row["n_segments"] = len(row["audio_path"])
        rows[cap] = row
    return rows


def _worker(args):
    parent, caps = args
    return parent["parent_audio_path"], segment_parent(parent, caps)


def validation_source(source, uri):
    return {
        "dataset_name": "jsonl",
        "jsonl_block_size": 64 * 1024 * 1024,
        "val_batch_size": -1,
        "jsonl_paths": uri,
        "add_task_info": {"style": "verb", "language": "English", "lang_hint": True},
        "post_process": {
            "add_field": {"fields": {"data_source": source}},
            "verl_format": {
                "prompt_key": "prompt",
                "extra_keys": [
                    "id",
                    "language",
                    "audio_path",
                    "parent_audio_path",
                    "n_segments",
                    "seg_start",
                    "seg_end",
                    "reference_scope",
                    "chunking_method",
                    "chunk_length_seconds",
                ],
            },
        },
    }


def canonical_bounds(parent):
    return [tuple(float(x) for x in path.rsplit("#", 1)[1].split(":")) for path in parent["audio_path"]]


def prepare(input_root, output_dir, caps, *, workers=1, sources=None, publish_root=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    sources = list(sources or EXPECTED_PARENTS)
    summaries = {cap: {"datasets": {}} for cap in caps}
    for source in sources:
        input_uri = f"{input_root.rstrip('/')}/{source}.jsonl.gz"
        parents = sorted(read_rows(input_uri), key=lambda row: row["parent_audio_path"])
        expected = EXPECTED_PARENTS[source]
        if len(parents) != expected or len({row["parent_audio_path"] for row in parents}) != expected:
            raise ValueError(f"Expected {expected} unique complete {source} recordings")
        jobs = [(parent, tuple(caps)) for parent in parents]
        if workers > 1:
            with mp.get_context("spawn").Pool(workers) as pool:
                results = dict(pool.imap_unordered(_worker, jobs, chunksize=1))
        else:
            results = dict(map(_worker, jobs))
        for cap in caps:
            cap_dir = output_dir / f"svad{cap:g}s"
            cap_dir.mkdir(exist_ok=True)
            target = cap_dir / f"{source}.jsonl.gz"
            digest = hashlib.sha256()
            audit = []
            with target.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
                for parent in parents:
                    row = results[parent["parent_audio_path"]][cap]
                    data = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode()
                    digest.update(data)
                    stream.write(data)
                    lengths = [e - s for s, e in row["svad_bounds"]]
                    audit.append(
                        {
                            "parent_audio_path": row["parent_audio_path"],
                            "duration": row["duration"],
                            "segments": row["n_segments"],
                            "segment_seconds": math.fsum(lengths),
                            "max_segment_seconds": max(lengths),
                            "forced_splits": row["svad_forced_splits"],
                            "method": row["chunking_method"],
                            "identical_to_canonical": [tuple(b) for b in row["svad_bounds"]]
                            == canonical_bounds(parent),
                            "reference_sha256": hashlib.sha256(row["text"].encode()).hexdigest(),
                        }
                    )
            all_lengths = [e - s for p in parents for s, e in results[p["parent_audio_path"]][cap]["svad_bounds"]]
            uri = f"{publish_root.rstrip('/')}/svad{cap:g}s/{source}.jsonl.gz" if publish_root else str(target)
            summaries[cap]["datasets"][source] = {
                "manifest": uri,
                "input_manifest": input_uri,
                "manifest_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "uncompressed_sha256": digest.hexdigest(),
                "parents": len(audit),
                "segments": len(all_lengths),
                "mean_segment_seconds": math.fsum(all_lengths) / len(all_lengths),
                "max_segment_seconds": max(all_lengths),
                "forced_split_segments": sum(a["forced_splits"] for a in audit),
                "fallback_parents": sum(a["method"] != "svad" for a in audit),
                "parents_identical_to_canonical": sum(a["identical_to_canonical"] for a in audit),
                "audio_seconds": math.fsum(a["duration"] for a in audit),
                "parent_audit": audit,
            }
            print(
                json.dumps(
                    {
                        k: v
                        for k, v in summaries[cap]["datasets"][source].items()
                        if k not in ("parent_audit", "manifest", "input_manifest")
                    }
                )
                + f" {source} cap={cap:g}",
                flush=True,
            )
    for cap in caps:
        cap_dir = output_dir / f"svad{cap:g}s"
        summary = {
            "chunking_method": "svad",
            "segmenter": "recipe.phimm.utils.svad.svad.SVadChunker defaults (vad-v1, onset 0.05, offset 0.25, "
            "min silence point 100 ms, long-silence rejection 5 s, 1 s collars, smoothing window 5)",
            "max_len_sec": cap,
            "min_seg_sec": MIN_SEG_SEC,
            "overlap": "retained collars, as in OpenASR_long_seg_presegment_30s",
            "oversize_policy": "SVadChunker fixed-window split at the cap (counted as forced_split_segments)",
            "reference_scope": "parent",
            "input_root": input_root,
            "audio_storage": "Existing complete ZIP members with new time selectors",
            **summaries[cap],
        }
        summary_bytes = (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode()
        (cap_dir / "preparation.json").write_bytes(summary_bytes)
        header = f"# @package data.val_data\n# SVAD cap {cap:g}s; full-parent references.\n"
        remote = [
            validation_source(s, f"{publish_root.rstrip('/')}/svad{cap:g}s/{s}.jsonl.gz" if publish_root else "")
            for s in sources
        ]
        (cap_dir / "val_data.yaml").write_text(header + yaml.safe_dump(remote, sort_keys=False))
        if publish_root:
            for name in [f"{s}.jsonl.gz" for s in sources] + ["preparation.json", "val_data.yaml"]:
                publish_identical(f"{publish_root.rstrip('/')}/svad{cap:g}s/{name}", (cap_dir / name).read_bytes())
    return summaries


def read_rows(uri):
    from recipe.phimm.data.u2_full_reference import read_rows as _read_rows

    return _read_rows(uri)


def publish_identical(uri, data):
    from recipe.phimm.data.u2_full_reference import publish_identical as _publish

    _publish(uri, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", default=INPUT_ROOT)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--caps", default="30,60,120", help="Comma-separated maximum segment lengths in seconds")
    parser.add_argument("--sources", default=",".join(EXPECTED_PARENTS))
    parser.add_argument("--workers", default=1, type=int)
    parser.add_argument("--publish-root")
    args = parser.parse_args()
    caps = [float(x) for x in args.caps.split(",")]
    if any(not math.isfinite(c) or c < 0.2 for c in caps):
        raise ValueError("Caps must be finite and at least 0.2 seconds")
    bf.configure(azure_write_chunk_size=512 * 1024, read_timeout=180)
    prepare(
        args.input_root,
        args.output_dir,
        caps,
        workers=args.workers,
        sources=args.sources.split(","),
        publish_root=args.publish_root,
    )


if __name__ == "__main__":
    main()
