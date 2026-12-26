"""远程单线程准备同源 org 长父录音，并核对 rmL-rs10/rs20；默认不发布。"""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import blobfile as bf
import numpy as np
from legacy_helpers import (
    OTHER_ROWS,
    RS6,
    SOURCES,
    OneRow,
    digest,
    duration_map,
    production_split,
    read_rows,
)


def summarize(values):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return {"n": 0}
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "p5": float(np.quantile(values, 0.05)),
        "p50": float(np.quantile(values, 0.50)),
        "p95": float(np.quantile(values, 0.95)),
        "below_2s_percent": float((values < 2).mean() * 100),
        "below_3s_percent": float((values < 3).mean() * 100),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def normalize_original(row, durations):
    path = row.get("audio_path") or row.get("audio_file") or row.get("audio_chunk")
    if isinstance(path, list):
        if len(path) != 1:
            raise ValueError("org 必须只有一个原录音，不得使用现成 rm23")
        path = path[0]
    if not isinstance(path, str) or not path or ";" in path:
        raise ValueError("org 必须是单条非空音频路径")
    path = path.removesuffix("#0%:100%")
    seconds = row.get("audio_length") or durations.get(path)
    if seconds is None or not np.isfinite(seconds) or not 0 < seconds <= 90:
        raise ValueError("org 时长无效或超过90秒，不能静默过滤或截断")
    if not isinstance(row.get("text"), str):
        raise ValueError("org 缺少字符串参考")
    return {
        "audio_path": path,
        "text": row["text"],
        "audio_length": float(seconds),
        "language": row.get("language") or "English",
        "id": str(row.get("id", path)),
    }


def choose_parent(originals, generator, allow_short=False):
    selected = []
    identities = set()
    seconds = 0.0
    attempts = 0
    while seconds < 600 and attempts < max(1000, len(originals) * 2):
        attempts += 1
        index = int(generator.integers(len(originals)))
        row = originals[index]
        if row["audio_path"] in identities or seconds + row["audio_length"] > 660:
            continue
        identities.add(row["audio_path"])
        selected.append(index)
        seconds += row["audio_length"]
    if seconds < 600:
        for index in generator.permutation(len(originals)):
            index = int(index)
            row = originals[index]
            if row["audio_path"] not in identities and seconds + row["audio_length"] <= 660:
                identities.add(row["audio_path"])
                selected.append(index)
                seconds += row["audio_length"]
                if seconds >= 600:
                    break
    if seconds < 600:
        unique = {row["audio_path"]: index for index, row in enumerate(originals)}
        indices = sorted(unique.values(), key=lambda index: originals[index]["audio_length"])
        direct = [index for index in indices if 600 <= originals[index]["audio_length"] <= 660]
        small = [index for index in indices if originals[index]["audio_length"] <= 60]
        large = [index for index in indices if 60 < originals[index]["audio_length"] < 600]
        if direct:
            return [direct[0]]
        small_seconds = sum(originals[index]["audio_length"] for index in small)
        starts = [[]] if small_seconds >= 600 else [[index] for index in large]
        for start in starts:
            fallback = list(start)
            total = sum(originals[index]["audio_length"] for index in fallback)
            if total + small_seconds < 600:
                continue
            for index in small:
                fallback.append(index)
                total += originals[index]["audio_length"]
                if total >= 600:
                    return fallback
        if len(large) >= 2 and 600 <= sum(originals[index]["audio_length"] for index in large[:2]) <= 660:
            return large[:2]
    if not selected or seconds < 600:
        raise ValueError("无法在不重复、不截断的条件下拼到600–660秒")
    return selected


def merge_parent(originals, indices, source, ordinal, seed):
    components = [originals[index] for index in indices]
    if len({component["audio_path"] for component in components}) != len(components):
        raise ValueError("同一父录音不能重复同一条 org")
    language = " ".join(dict.fromkeys(component["language"] for component in components))
    metadata = {
        "source_indices": indices,
        "source_ids": [component["id"] for component in components],
        "source_paths": [component["audio_path"] for component in components],
        "source_references": [component["text"] for component in components],
        "source_seconds": [component["audio_length"] for component in components],
        "source_languages": [component["language"] for component in components],
        "merge_seed": seed,
    }
    return {
        "id": f"{source}-RM10M-{ordinal:06d}",
        "audio_path": ";".join(component["audio_path"] for component in components),
        "text": " ".join(component["text"] for component in components),
        "audio_length": sum(component["audio_length"] for component in components),
        "language": language,
        "random_merge_count": len(components),
        "random_merge_metadata_json": json.dumps(metadata, ensure_ascii=False),
    }


def split_parent(split, row, index, count):
    candidate = split(OneRow(row, index), count=[count, count], seed=42, mode="even_jitter", jitter=0.2)
    boundaries = [
        tuple(map(float, path.rsplit("#", 1)[1].replace("%", "").split(":"))) for path in candidate["audio_path"]
    ]
    if len(boundaries) != count or boundaries[0][0] != 0 or boundaries[-1][1] != 100:
        raise ValueError("新切分未覆盖整条父录音")
    if any(end <= start for start, end in boundaries):
        raise ValueError("新切分有非正时长")
    if any(left[1] != right[0] for left, right in zip(boundaries, boundaries[1:], strict=False)):
        raise ValueError("新切分有间隙或重叠")
    if candidate["text"] != row["text"]:
        raise ValueError("切分改动了整父参考")
    return boundaries, [(end - start) * row["audio_length"] / 100 for start, end in boundaries]


def batch_plan(count):
    target_rows = sum(quota for _, quota, _ in SOURCES)
    total_rows = target_rows + OTHER_ROWS
    segments_per_parent = (count * target_rows + OTHER_ROWS) / total_rows
    reference = (6 * target_rows + OTHER_ROWS) / total_rows * 128
    candidates = [
        {
            "batch": batch,
            "segments_mean": segments_per_parent * batch,
            "relative_to_rs6": segments_per_parent * batch / reference,
        }
        for batch in range(8, 257, 8)
    ]
    selected = dict(min(candidates, key=lambda candidate: abs(candidate["relative_to_rs6"] - 1)))
    selected["within_five_percent"] = abs(selected["relative_to_rs6"] - 1) <= 0.05
    selected["rs6_segments_mean"] = reference
    selected["segments_per_parent_mean"] = segments_per_parent
    selected["total_segments_1367_steps_mean"] = selected["segments_mean"] * 1367
    selected["sampled_segments_1367_steps_n8_mean"] = selected["segments_mean"] * 1367 * 8
    selected["adjacent_candidates"] = [
        candidate for candidate in candidates if abs(candidate["batch"] - selected["batch"]) <= 8
    ]
    return selected


def publish_immutable(path, uri):
    expected = digest(path)
    if not bf.exists(uri):
        with path.open("rb") as source, bf.BlobFile(uri, "wb") as destination:
            while chunk := source.read(4 * 1024 * 1024):
                destination.write(chunk)
    checksum = hashlib.sha256()
    with bf.BlobFile(uri, "rb") as source:
        while chunk := source.read(4 * 1024 * 1024):
            checksum.update(chunk)
    if checksum.hexdigest() != expected:
        raise ValueError("目标已有不同数据，禁止覆盖")


def prepare(args):
    args.root.mkdir(parents=True, exist_ok=True)
    split = production_split(args.repo)
    durations = duration_map(args.cache)
    report = {
        "observed_PST": datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S PST"),
        "base_commit": args.base,
        "split_commit": RS6,
        "script_sha256": digest(Path(__file__)),
        "helper_sha256": digest(Path(__file__).with_name("legacy_helpers.py")),
        "research_line": True,
        "seed": args.seed,
        "reference_policy": "同源随机拼不同org；无静音、不截断；文本按顺序用单个空格连接；整父参考评分",
        "sampling_policy": "跨父允许复用；每次等概率抽原始行，父内重复及超过660秒的候选重抽；600秒即停止",
        "split": {"counts": [10, 20], "seed": 42, "mode": "even_jitter", "jitter": 0.2},
        "sources": {},
        "variants": {},
        "samples": [],
        "published": args.publish,
        "train_authorized": False,
    }
    all_lengths = {10: [], 20: []}
    for name, quota, loader_seed in SOURCES:
        source_path = args.org / (name + "-org.jsonl")
        originals = [normalize_original(row, durations) for row in read_rows(source_path)]
        generator = np.random.default_rng(args.seed + loader_seed)
        parent_lengths = []
        component_counts = []
        appearance = np.zeros(len(originals), dtype=np.int64)
        lengths = {10: [], 20: []}
        sample_indices = set(np.random.default_rng(20261218).choice(quota, 4, replace=False).tolist())
        output = args.root / (name + "_rml_org.jsonl.gz")
        temporary = output.with_suffix(output.suffix + ".tmp")
        empty_parents = 0
        fingerprints = set()
        with temporary.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
            for ordinal in range(quota):
                indices = choose_parent(originals, generator, allow_short=name == "fl")
                row = merge_parent(originals, indices, name, ordinal, args.seed + loader_seed)
                for index in indices:
                    appearance[index] += 1
                parent_lengths.append(row["audio_length"])
                component_counts.append(len(indices))
                empty_parents += not row["text"].strip()
                fingerprints.add(hashlib.sha256(row["audio_path"].encode()).hexdigest())
                sample = {"source": name, "ordinal": ordinal, "parent": row, "variants": {}}
                for count in (10, 20):
                    boundaries, seconds = split_parent(split, row, ordinal, count)
                    lengths[count].extend(seconds)
                    if ordinal in sample_indices:
                        sample["variants"][str(count)] = {
                            "boundaries_percent": boundaries,
                            "segment_seconds": seconds,
                            "parent_reference_unchanged": True,
                        }
                if ordinal in sample_indices:
                    report["samples"].append(sample)
                stream.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode())
        temporary.replace(output)
        uri = args.destination + output.name
        if args.publish:
            publish_immutable(output, uri)
        report["sources"][name] = {
            "input_path": str(source_path),
            "input_sha256": digest(source_path),
            "input_rows": len(originals),
            "unique_input_paths": len({row["audio_path"] for row in originals}),
            "output_parent_rows": quota,
            "distinct_output_combinations": len(fingerprints),
            "merge_seed": args.seed + loader_seed,
            "loader_seed": loader_seed,
            "parent_seconds": summarize(parent_lengths),
            "components_per_parent": summarize(component_counts),
            "component_count_histogram": dict(Counter(component_counts)),
            "org_appearances_in_prepared_manifest": summarize(appearance),
            "unused_org_rows": int((appearance == 0).sum()),
            "empty_parent_references": empty_parents,
            "output_path": str(output),
            "output_uri": uri,
            "output_sha256": digest(output),
            "segment_seconds": {str(count): summarize(lengths[count]) for count in (10, 20)},
        }
        for count in (10, 20):
            all_lengths[count].extend(lengths[count])
        print(
            json.dumps(
                {"source": name, "parents": quota, "parent_seconds": summarize(parent_lengths)}, ensure_ascii=False
            ),
            flush=True,
        )
    for count in (10, 20):
        report["variants"][str(count)] = {
            "segment_seconds": summarize(all_lengths[count]),
            "short_segment_gate": "below_3s_percent <= 5" if count == 10 else "无段长门槛，按最新主人指令",
            "short_segment_gate_pass": summarize(all_lengths[count])["below_3s_percent"] <= 5 if count == 10 else True,
            "batch_plan": batch_plan(count),
            "extra_scorer_calls_per_multisegment_trajectory_N2": count + 1,
        }
    (args.root / "preflight.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"variants": report["variants"], "train_authorized": False}, ensure_ascii=False), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("/root/code/verl"))
    parser.add_argument("--org", type=Path, default=Path("/root/segcf-rs6-data"))
    parser.add_argument("--cache", type=Path, default=Path("/root/segcf-rm23rs-preflight"))
    parser.add_argument("--root", type=Path, default=Path("/work/rm10m-data"))
    parser.add_argument("--base", required=True)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument(
        "--destination", default="az://orngwus2cresco/data/boren/data/Training/random_merge_10m_segcf_20261225_v1/"
    )
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    prepare(args)


if __name__ == "__main__":
    main()
# SPDX-License-Identifier: Apache-2.0
