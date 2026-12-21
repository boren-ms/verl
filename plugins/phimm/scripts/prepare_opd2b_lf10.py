"""Build OPD-2b 60-90 s parents (lf10) from the train_v1 org manifests; no training.

A parent joins strictly contiguous org rows of one recording (earnings/quartr: consecutive ``_segN``;
Fisher: same recording, gap <= 2 s) until it reaches 60 s; starts that pass 90 s are dropped (no
truncation, no padding). ``audio_path`` is the ``;``-joined org audio, ``text`` the space-joined org
text. Training splits each parent into K10 with ``random_split`` (even_jitter, jitter 0.2, seed 42).
Run on a remote CPU node: nice 19, CUDA hidden, one thread per math library.
"""

import argparse
import hashlib
import json
import os
import random
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import blobfile as bf
import numpy as np

ROOT = "az://orngwus2cresco/data/boren/outputs/opd_2b/train_data/"
DESTINATION = ROOT + "lf10_v1/"
SOURCES = {"earnings": "v1/earnings_org.jsonl", "quartr": "v1/quartr_org.jsonl", "fisher": "v1/fisher_org.jsonl"}
# controlled_A.yaml per-source rows (earnings_org, fisher_org, quartr_b2_1st74_org) over 1704 batches.
A_ROWS = {"earnings": 78736, "fisher": 82304, "quartr": 29872}
BATCHES = 1704
SPLIT = {"count": [10, 10], "mode": "even_jitter", "jitter": 0.2, "seed": 42}


def summarize(values):
    values = np.asarray(values, dtype=float)
    quantiles = np.quantile(values, [0.05, 0.5, 0.95])
    return {"count": int(values.size), "mean": float(values.mean()), "min": float(values.min())} | {
        "p5": float(quantiles[0]),
        "p50": float(quantiles[1]),
        "p95": float(quantiles[2]),
        "max": float(values.max()),
    }


def component_path(row):
    paths = row["audio_path"]
    if not isinstance(paths, list) or len(paths) != 1 or not isinstance(paths[0], str):
        raise ValueError(f"org row must have one audio path: {row['id']}")
    return paths[0].removesuffix("#0%:100%")


def recordings(source, rows):
    groups = defaultdict(list)
    for row in rows:
        if source == "fisher":
            groups[row["recording_id"]].append((float(row["source_start_s"]), row))
        else:
            match = re.fullmatch(r"(.*)_seg(\d+)(_[\w.-]+)?", row["id"])
            if match is None:
                raise ValueError(f"cannot order org row {row['id']}")
            groups[match[1] + (match[3] or "")].append((int(match[2]), row))
    return {key: sorted(items, key=lambda item: item[0]) for key, items in groups.items()}


def contiguous(source, previous, current):
    if source == "fisher":
        return float(current[1]["source_start_s"]) - float(previous[1]["source_end_s"]) <= 2.0
    return current[0] == previous[0] + 1


def candidates(source, rows):
    found, rejected = [], {"over_90s": 0, "break_or_tail_below_60s": 0}
    for key, items in recordings(source, rows).items():
        for start in range(len(items)):
            parts, seconds = [items[start]], float(items[start][1]["audio_length"])
            for item in items[start + 1 :]:
                if seconds >= 60 or not contiguous(source, parts[-1], item):
                    break
                parts.append(item)
                seconds += float(item[1]["audio_length"])
            if seconds < 60:
                rejected["break_or_tail_below_60s"] += 1
            elif seconds > 90:
                rejected["over_90s"] += 1
            else:
                found.append((key, [row for _, row in parts]))
    return found, rejected


def parent_row(source, ordinal, key, parts):
    return {
        "id": f"opd2b_lf10_{source}_{ordinal:06d}",
        "recording_id": key,
        "audio_path": ";".join(component_path(row) for row in parts),
        "text": " ".join(row["text"] for row in parts),
        "audio_length": round(sum(float(row["audio_length"]) for row in parts), 4),
        "language": "English",
        "keywords": list(dict.fromkeys(k for row in parts for k in (row.get("keywords") or []))),
        "source_ids": [row["id"] for row in parts],
        "random_merge_count": len(parts),
    }


def largest_remainder(total, weights):
    raw = {key: total * value / sum(weights.values()) for key, value in weights.items()}
    counts = {key: int(value) for key, value in raw.items()}
    for key in sorted(raw, key=lambda k: raw[k] - counts[k], reverse=True)[: total - sum(counts.values())]:
        counts[key] += 1
    return counts


def production_split(parents):
    """``random_split`` of the training config on the parent manifest (index-seeded per row)."""
    import datasets

    from recipe.phimm.data.dataset import random_split

    ds = datasets.Dataset.from_list([{"audio_path": row["audio_path"]} for row in parents])
    return random_split(ds, **SPLIT)["audio_path"]


def decode_check(parent, paths, index):
    from recipe.phimm.utils.audio import load_raw_audio

    pieces = [load_raw_audio({"audio_path": path}) for path in parent["audio_path"].split(";")]
    expected = np.concatenate([np.asarray(audio) for audio, _ in pieces])
    segments = [load_raw_audio({"audio_path": path}) for path in paths]
    actual = np.concatenate([np.asarray(audio) for audio, _ in segments])
    rates = {rate for _, rate in pieces + segments}
    if rates != {16000} or not np.array_equal(expected, actual):
        raise ValueError(f"K10 segments do not reproduce the joined org audio: {parent['id']}")
    return {
        "id": parent["id"],
        "index": index,
        "samples": int(actual.size),
        "seconds": actual.size / 16000,
        "manifest_seconds": parent["audio_length"],
        "segment_seconds": [round(len(audio) / 16000, 3) for audio, _ in segments],
        "pcm_sha256": hashlib.sha256(actual.tobytes()).hexdigest(),
    }


def segment_seconds(parents, splits):
    out = []
    for row, paths in zip(parents, splits, strict=True):
        bounds = [tuple(float(x) for x in path.rsplit("#", 1)[1].replace("%", "").split(":")) for path in paths]
        if len(bounds) != 10 or bounds[0][0] != 0 or bounds[-1][1] != 100:
            raise ValueError(f"K10 does not cover the parent: {row['id']}")
        if any(left[1] != right[0] for left, right in zip(bounds, bounds[1:], strict=False)):
            raise ValueError(f"K10 cuts are not contiguous: {row['id']}")
        out.extend((end - start) * row["audio_length"] / 100 for start, end in bounds)
    return out


def prepare(args):
    if os.getpriority(os.PRIO_PROCESS, 0) != 19 or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("run with nice 19 and CUDA_VISIBLE_DEVICES=")
    args.output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(args.seed)
    receipt = {"sources": {}, "split": SPLIT, "seed": args.seed}
    for source, path in SOURCES.items():
        with bf.BlobFile(ROOT + path, "rb") as stream:
            raw = stream.read()
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        found, rejected = candidates(source, rows)
        if source == "fisher" and len(found) > args.fisher_parents:
            found = rng.sample(found, args.fisher_parents)
        parents = [parent_row(source, i, key, parts) for i, (key, parts) in enumerate(found)]
        splits = production_split(parents)
        seconds = segment_seconds(parents, splits)
        checks = [decode_check(parents[i], splits[i], i) for i in rng.sample(range(len(parents)), args.decode_checks)]
        manifest = args.output / f"{source}_lf10.jsonl"
        manifest.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in parents))
        receipt["sources"][source] = {
            "org_uri": ROOT + path,
            "org_sha256": hashlib.sha256(raw).hexdigest(),
            "org_rows": len(rows),
            "rejected_starts": rejected,
            "parents": len(parents),
            "parent_seconds": summarize([row["audio_length"] for row in parents]),
            "rows_per_parent": summarize([row["random_merge_count"] for row in parents]),
            "k10_segment_seconds": summarize(seconds),
            "decode_checks": checks,
            "manifest_uri": DESTINATION + manifest.name,
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        }
        print(json.dumps({source: {k: v for k, v in receipt["sources"][source].items() if k != "decode_checks"}}))
    # data.mix per source over 1704 batches (training stops at 852): D = 14 parents + 56 org rows
    # per batch (equal audio), E = 28 parents per batch.
    receipt["mix"] = {
        "D_parents": largest_remainder(14 * BATCHES, A_ROWS),
        "D_org": largest_remainder(56 * BATCHES, A_ROWS),
        "E_parents": largest_remainder(28 * BATCHES, A_ROWS),
    }
    receipt["timestamp"] = datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S PST")
    report = args.output / "receipt.json"
    report.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(receipt["mix"]))
    if args.publish:
        for local in sorted(args.output.glob("*")):
            uri = DESTINATION + local.name
            if bf.exists(uri):
                raise RuntimeError(f"refusing to overwrite {uri}")
            with bf.BlobFile(uri, "wb") as stream:
                stream.write(local.read_bytes())
            with bf.BlobFile(uri, "rb") as stream:
                if stream.read() != local.read_bytes():
                    raise RuntimeError(f"read-back mismatch {uri}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--fisher-parents", type=int, default=40000)
    parser.add_argument("--decode-checks", type=int, default=10)
    parser.add_argument("--publish", action="store_true")
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
