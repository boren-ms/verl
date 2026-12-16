#!/usr/bin/env python3
"""Prepare Second33 org data and audit its existing online random_split view.

Run on a remote CPU with OMP/MKL threads limited to one. Audio stays unchanged.
Event exclusions must be supplied after reviewing the separate overlap audit.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import types
from collections import Counter
from pathlib import Path

DELIVERY = "az://orngwus2cresco/data/speech/users/qimiao/EarningsCall_Quartr_FY27_Batch2_Parital_Second33/"
SPLIT_ROOT = "az://orngwus2cresco/data/boren/data/Training/quartr_b2_2nd33_split_20261215_v1"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))


def datasource(path, variant):
    return {
        "dataset_name": "jsonl",
        "jsonl_paths": path,
        "add_task_info": {"style": "verb", "language": "English", "lang_hint": True},
        "post_process": {
            "add_field": {"fields": {"data_source": "quartr_b2_2nd33_" + variant}},
            "verl_format": {"prompt_key": "prompt", "extra_keys": ["audio_length"]},
        },
    }


def row_stats(rows):
    counts = [len(row["audio_path"]) if isinstance(row["audio_path"], list) else 1 for row in rows]
    seconds = sum(row["audio_length"] for row in rows)
    return {
        "rows": len(rows),
        "events": len({row["event_id"] for row in rows}),
        "seconds": seconds,
        "hours": seconds / 3600,
        "segments": sum(counts),
        "segment_counts": dict(Counter(counts)),
        "average_segment_seconds": seconds / sum(counts),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tsv", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True, help="Full Azure source list JSON")
    parser.add_argument("--exclusions", type=Path, required=True, help="Reviewed JSON with excluded_event_ids")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    # Avoid verl's eager Ray initialization during data-only preparation.
    package = types.ModuleType("verl")
    package.__path__ = [str(args.repo / "verl")]
    sys.modules.setdefault("verl", package)
    sys.path.insert(0, str(args.repo / "plugins/phimm/src"))
    import yaml
    from datasets import disable_progress_bars

    from recipe.phimm.data.dataset import jsonl_dataset, process_ds

    disable_progress_bars()
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=False)
    inventory = {row["name"]: row["properties"]["contentLength"] for row in json.loads(args.inventory.read_text())}
    source_prefix = "users/qimiao/EarningsCall_Quartr_FY27_Batch2_Parital_Second33/"
    with args.tsv.open(encoding="utf-8-sig", newline="") as handle:
        source = list(csv.DictReader(handle, delimiter="\t"))
    delivery, seen = [], set()
    for row in source:
        path = row["Audio"].replace("\\", "/")
        match = re.fullmatch(r"audio/(event_(\d+)(?:_chunk_\d+)?_seg\d+(?:_[\w.-]+)?)\.wav", path)
        duration = float(row["Duration_Seconds"])
        if not match or path in seen or source_prefix + path not in inventory:
            raise ValueError(f"Invalid, repeated, or absent audio: {path}")
        if not row["Transcription"].strip() or not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Invalid reference or duration: {path}")
        if row["Event_ID"] != match[2]:
            raise ValueError(f"Event_ID disagrees with audio filename: {path}")
        seen.add(path)
        delivery.append(
            {
                **row,
                "id": match[1],
                "event_id": match[2],
                "audio_path": path,
                "audio_length": duration,
                "display_ne_tagged": row["Transcription"],
            }
        )
    write_rows(root / "quartr_b2_2nd33.jsonl", delivery)
    ds = process_ds(
        jsonl_dataset(str(root / "quartr_b2_2nd33.jsonl")),
        path_map={"field": "audio_path", "src_part": "audio/", "dst_part": DELIVERY + "audio/"},
        rename_fields={"mappings": {"text": "display_ne_tagged"}},
        clean_tagged_text={},
    )
    exclusions = json.loads(args.exclusions.read_text())
    excluded = set(map(str, exclusions["excluded_event_ids"]))
    assert excluded <= {row["event_id"] for row in delivery}
    overlap_rows, short_rows, original = [], [], []
    for row in ds:
        if row["event_id"] in excluded:
            overlap_rows.append(row["id"])
        elif row["audio_length"] < 1:
            short_rows.append(row["id"])
        else:
            # A scalar whole-clip source is the native input for random_segment.
            # No stale random_segment_count=1 or earnings_variant is propagated.
            original.append(
                {key: row[key] for key in ["id", "event_id", "text", "audio_length", "keywords", "audio_path"]}
                | {"language": "English", "earnings_original_source": "quartr_b2_2nd33"}
            )
    org_path = root / "quartr_b2_2nd33_org.jsonl"
    write_rows(org_path, original)
    org_uri = SPLIT_ROOT + "/quartr_b2_2nd33_org.jsonl"
    options = {"count": [2, 3], "seed": 42, "num_proc": 1}
    segmented = list(process_ds(jsonl_dataset(str(org_path)), random_split=options))
    assert len(segmented) == len(original)
    assert all(
        row["id"] == before["id"] and row["text"] == before["text"] and row["keywords"] == before["keywords"]
        for row, before in zip(segmented, original, strict=True)
    )
    lengths = []
    for row in segmented:
        previous = 0.0
        for path in row["audio_path"]:
            start, end = map(float, re.search(r"#([\d.eE+-]+)%:([\d.eE+-]+)%$", path).groups())
            assert abs(start - previous) < 1e-8 and end > start
            lengths.append((end - start) / 100 * row["audio_length"])
            previous = end
        assert previous == 100
    rs23_source = datasource(org_uri, "rs23")
    rs23_source["pre_process"] = {"random_split": {"count": [2, 3], "seed": 42}}
    (root / "quartr_b2_2nd33_rs23.yaml").write_text(yaml.safe_dump([rs23_source], sort_keys=False))
    (root / "quartr_b2_2nd33_org.yaml").write_text(yaml.safe_dump([datasource(org_uri, "org")], sort_keys=False))
    (root / "quartr_b2_2nd33.jsonl").unlink()
    stats = {
        "delivery": row_stats(delivery),
        "after_event_exclusions": row_stats([r for r in delivery if r["event_id"] not in excluded]),
        "org": row_stats(original),
        "rs23": row_stats(segmented),
        "excluded_event_ids": sorted(excluded),
        "excluded_overlap_clip_ids": overlap_rows,
        "excluded_under_1s_clip_ids": short_rows,
        "minimum_segment_seconds": min(lengths),
        "segments_under_1s": sum(x < 1 for x in lengths),
        "parent_rows_under_2s": sum(row["audio_length"] < 2 for row in original),
        "two_epoch_steps_at_batch128": 2 * ((len(original) + len(segmented)) // 128),
        "tsv_sha256": sha256(args.tsv),
        "inventory_sha256": sha256(args.inventory),
        "exclusions_sha256": sha256(args.exclusions),
        "org_audio_schema_zh": (
            "audio_path 为完整音频的标量 URI，便于现有 random_split 读取；与 First74 单元素全范围列表语义一致。"
        ),
        "rs23_policy_zh": (
            "现有 pre_process.random_split；count=[2,3]；seed=42+行号；dataset加载时固定；"
            "不设最短段长；每行保留完整参考；每个epoch不重抽。"
        ),
        "files": {},
    }
    for path in sorted(root.glob("*.jsonl")):
        assert list(jsonl_dataset(str(path))) == [json.loads(line) for line in path.read_text().splitlines()]
        stats["files"][path.name] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    (root / "preparation.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if not k.endswith("_clip_ids")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
