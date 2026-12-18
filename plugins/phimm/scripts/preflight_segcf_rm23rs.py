"""在远程 CPU 上只读审计 rm23-rs10/rs20；不发布训练数据、不启动训练。"""

import argparse
import ast
import gzip
import hashlib
import json
import random
import subprocess
from collections import Counter
from collections.abc import Sequence as SequenceABC
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import blobfile as bf
import numpy as np
import yaml

RS6 = "152a26f3ce25318e1f241e14c51e5bcd9f566ddd"
BLOB = "az://orngwus2cresco/data/boren/data/Training/"
DATASET = "plugins/phimm/src/recipe/phimm/data/dataset.py"
CONFIG = "plugins/phimm/src/recipe/phimm/config/data/train_data/offline_audio"
SOURCES = [
    ("earnings", 22481, 43),
    ("fisher", 25994, 47),
    ("quartr", 9219, 53),
    ("ml1k", 11000, 51),
    ("fl", 1928, 45),
]
OTHER_ROWS = 104434


def git_show(repo, revision, path):
    return subprocess.check_output(["git", "-C", str(repo), "show", f"{revision}:{path}"], text=True)


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            checksum.update(chunk)
    return checksum.hexdigest()


def read_rows(path):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def cached(uri, root):
    suffix = ".jsonl.gz" if uri.endswith(".gz") else ".jsonl"
    target = root / (hashlib.sha256(uri.encode()).hexdigest() + suffix)
    if not target.exists():
        temporary = target.with_suffix(target.suffix + ".tmp")
        with bf.BlobFile(uri, "rb") as source, temporary.open("wb") as destination:
            while chunk := source.read(4 * 1024 * 1024):
                destination.write(chunk)
        temporary.replace(target)
    return target


def summary(values):
    values = np.asarray(values, dtype=float)
    if not values.size:
        return {"n": 0}
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "p5": float(np.quantile(values, 0.05)),
        "p50": float(np.quantile(values, 0.50)),
        "p95": float(np.quantile(values, 0.95)),
        "below_3s_percent": float((values < 3).mean() * 100),
        "min": float(values.min()),
    }


class OneRow:
    def __init__(self, row, index):
        self.row = row
        self.index = index

    def map(self, function, **kwargs):
        return {**self.row, **function(self.row, self.index)}


def production_split(repo):
    tree = ast.parse(git_show(repo, RS6, DATASET))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "random_split")
    namespace = {"SequenceABC": SequenceABC, "random": random}
    audio_source = git_show(repo, RS6, "verl/audio_source.py")
    exec(compile(audio_source, "verl/audio_source.py", "exec"), namespace)
    exec(compile(ast.Module(body=[function], type_ignores=[]), DATASET, "exec"), namespace)
    return namespace["random_split"]


def source_uris(repo, base, name):
    if name in {"earnings", "fisher", "fl"}:
        documents = yaml.safe_load(git_show(repo, base, f"{CONFIG}/merge/{name}_rm23.yaml"))
        return [
            uri
            for entry in documents
            for uri in ([entry["jsonl_paths"]] if isinstance(entry["jsonl_paths"], str) else entry["jsonl_paths"])
        ]
    if name == "quartr":
        return [BLOB + "2611v2s3a_eur_full_verb_v1/quartr_b2_1st74_org.jsonl"]
    return ["az://orngwus2cresco/data/speech/users/boren/foreign_language_1k_09e24427354c1064/train_1k.jsonl"]


def duration_map(root):
    path = cached(BLOB + "random_sc4_segcf_repro_twice_min1s_20261215_v1/multilingual_1k_sc4_2x.jsonl.gz", root)
    durations = {}
    for row in read_rows(path):
        parent = row["audio_path"][0].rsplit("#", 1)[0].removesuffix("#0%:100%")
        durations[parent] = row["audio_length"]
    return durations


def segment_lengths(split, duration, index, count):
    candidate = split(
        OneRow({"audio_path": "audit.wav"}, index), count=[count, count], mode="even_jitter", jitter=0.2, seed=42
    )
    boundaries = [
        tuple(map(float, path.rsplit("#", 1)[1].replace("%", "").split(":"))) for path in candidate["audio_path"]
    ]
    return [(end - start) * duration / 100 for start, end in boundaries]


def alternatives(indexed_parents, split):
    report = {"fixed_K": {}}
    for count in range(1, 11):
        lengths = [
            length for duration, index in indexed_parents for length in segment_lengths(split, duration, index, count)
        ]
        report["fixed_K"][str(count)] = summary(lengths)
    adaptive_lengths = []
    adaptive_counts = Counter()
    for duration, index in indexed_parents:
        count = max(1, min(20, int(duration / 5)))
        adaptive_counts[str(count)] += 1
        adaptive_lengths.extend(segment_lengths(split, duration, index, count))
    report["adaptive_K_floor_parent_over_5_cap20"] = {
        "segment_seconds": summary(adaptive_lengths),
        "K_counts": dict(adaptive_counts),
        "note": "只做估计，不改数据；原父录音小于3秒时K1仍短，需另行决定是否再拼接",
    }
    report["remerge_minimum_parent_seconds_for_guaranteed_3s"] = {"10": 50, "20": 100}
    report["remerge_statistical_scenarios"] = {
        "note": "所有父录音至少42s/84s时，独立连续均匀抖动模型预测短段约3.265%/3.673%；不是实测重新拼接数据",
        "10": {"minimum_parent_seconds": 42, "expected_below_3s_percent": 100 * 0.8 * (3 / 4.2 - 0.6) ** 2 / 0.32},
        "20": {"minimum_parent_seconds": 84, "expected_below_3s_percent": 100 * 0.9 * (3 / 4.2 - 0.6) ** 2 / 0.32},
    }
    return report


def rs6_parent_comparison(args, durations):
    locations = {
        "earnings": BLOB + "2611v2s3a_eur_full_verb_v1/earnings_org.jsonl",
        "fisher": BLOB + "earnings_fl_fisher_split_20261130_v1/fisher_org.jsonl",
        "fl": BLOB + "earnings_fl_fisher_split_20261130_v1/fl_org.jsonl",
    }
    report = {"sources": {}}
    combined = []
    for name, quota, seed in SOURCES:
        uri = locations.get(name) or source_uris(args.repo, args.base, name)[0]
        existing = args.rs6_root / (name + "-org.jsonl")
        path = existing if existing.exists() else cached(uri, args.root)
        rows = list(read_rows(path))
        indices = np.random.default_rng(seed).permutation(len(rows))[:quota].tolist()
        lengths = []
        for index in indices:
            row = rows[index]
            parent = row.get("audio_path") or row.get("audio_file") or row.get("audio_chunk")
            parent = parent[0] if isinstance(parent, list) else parent
            parent = parent.removesuffix("#0%:100%")
            duration = row.get("audio_length") or durations.get(parent)
            if not duration or not np.isfinite(duration) or duration <= 0:
                raise ValueError(f"rs6 {name}第{index}行无有效时长")
            lengths.append(duration)
        report["sources"][name] = {
            "input_uri": uri,
            "input_sha256": digest(path),
            "selected_rows": len(indices),
            "parent_seconds": summary(lengths),
        }
        combined.extend(lengths)
    report["combined_parent_seconds"] = summary(combined)
    return report


def audit(args):
    args.root.mkdir(parents=True, exist_ok=True)
    split = production_split(args.repo)
    durations = duration_map(args.root)
    report = {
        "observed_PST": datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S PST"),
        "base_commit": args.base,
        "rs6_commit": RS6,
        "script_sha256": digest(Path(__file__)),
        "research_line": True,
        "read_only": True,
        "reference_policy": "rs6保留整条父参考，不切分参考，不提供词时间戳；不能据此声称段参考声学对齐",
        "source_definition_conflicts": [
            "fisher_rm23是contiguous23，不是随机拼接原始录音",
            "fl_rm23是同一org随机切2至3段，不是拼接2至3条原始录音",
        ],
        "sources": {},
        "variants": {},
        "samples": [],
    }
    all_lengths = {10: [], 20: []}
    indexed_parents = []
    named_rm23_parents = []
    for name, quota, seed in SOURCES:
        rows = []
        provenance = []
        for uri in source_uris(args.repo, args.base, name):
            path = cached(uri, args.root)
            source_rows = list(read_rows(path))
            provenance.append({"uri": uri, "sha256": digest(path), "rows": len(source_rows)})
            rows.extend(source_rows)
        if not rows:
            raise ValueError(f"{name}来源为空")
        full_passes, remainder = divmod(quota, len(rows))
        permutation = np.random.default_rng(seed).permutation(len(rows)).tolist()
        selected = permutation * full_passes + permutation[:remainder]
        sample_indices = set(np.random.default_rng(20261218).choice(sorted(set(selected)), 4, replace=False).tolist())
        lengths = {10: [], 20: []}
        empty_refs = 0
        native_ref_counts = Counter()
        parent_lengths = []
        for index in selected:
            row = rows[index]
            paths = row.get("audio_path") or row.get("audio_file") or row.get("audio_chunk")
            paths = paths if isinstance(paths, list) else [paths]
            if not paths or any(not isinstance(path, str) or not path for path in paths):
                raise ValueError(f"{name}第{index}行无有效audio_path")
            parent = ";".join(paths) if len(paths) > 1 else paths[0].removesuffix("#0%:100%")
            duration = row.get("audio_length") or durations.get(parent)
            if not duration or not np.isfinite(duration) or duration <= 0:
                raise ValueError(f"{name}第{index}行缺少有效时长")
            parent_lengths.append(duration)
            indexed_parents.append((duration, index))
            reference = row.get("text")
            empty_refs += int(not isinstance(reference, str) or not reference.strip())
            native_refs = row.get("segment_reference_texts")
            native_ref_counts[str(len(native_refs) if isinstance(native_refs, list) else 0)] += 1
            sample = {
                "source": name,
                "source_row": index,
                "id": row.get("id"),
                "parent_seconds": duration,
                "input_audio_paths": paths,
                "parent_reference": reference,
                "native_segment_reference_count": len(native_refs) if isinstance(native_refs, list) else 0,
                "variants": {},
            }
            for count in (10, 20):
                candidate = split(
                    OneRow({**row, "audio_path": parent}, index),
                    count=[count, count],
                    mode="even_jitter",
                    jitter=0.2,
                    seed=42,
                )
                boundaries = [
                    tuple(map(float, path.rsplit("#", 1)[1].replace("%", "").split(":")))
                    for path in candidate["audio_path"]
                ]
                assert len(boundaries) == count and boundaries[0][0] == 0 and boundaries[-1][1] == 100
                assert all(start < end for start, end in boundaries)
                assert all(left[1] == right[0] for left, right in zip(boundaries, boundaries[1:], strict=False))
                assert candidate.get("text") == row.get("text")
                segment_lengths = [(end - start) * duration / 100 for start, end in boundaries]
                lengths[count].extend(segment_lengths)
                sample["variants"][str(count)] = {
                    "segment_seconds": segment_lengths,
                    "boundaries_percent": boundaries,
                    "parent_reference_unchanged": True,
                    "native_segment_references_stale": isinstance(native_refs, list) and len(native_refs) != count,
                    "word_level_alignment_verified": False,
                }
            if index in sample_indices:
                report["samples"].append(sample)
                sample_indices.remove(index)
        report["sources"][name] = {
            "inputs": provenance,
            "full_rows": len(rows),
            "selected_rows": quota,
            "full_passes": full_passes,
            "remainder": remainder,
            "unique_selected_rows": len(set(selected)),
            "sampling_seed": seed,
            "selected_indices_sha256": hashlib.sha256(json.dumps(selected).encode()).hexdigest(),
            "parent_seconds": summary(parent_lengths),
            "empty_parent_references": empty_refs,
            "native_segment_reference_counts": dict(native_ref_counts),
            "replacement": "rm23" if name in {"earnings", "fisher", "fl"} else "rs6原org保留",
            "variants": {str(count): summary(lengths[count]) for count in lengths},
        }
        for count in all_lengths:
            all_lengths[count].extend(lengths[count])
        if name in {"earnings", "fisher", "fl"}:
            named_rm23_parents.extend(parent_lengths)
        print(
            json.dumps(
                {
                    "source": name,
                    "selected_rows": quota,
                    "empty_refs": empty_refs,
                    "variants": report["sources"][name]["variants"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    target_rows = sum(quota for _, quota, _ in SOURCES)
    for count, values in all_lengths.items():
        segments_per_batch = 128 * (OTHER_ROWS + target_rows * count) / (OTHER_ROWS + target_rows)
        stats = summary(values)
        report["variants"][str(count)] = {
            "target_segment_seconds": stats,
            "target_rows": target_rows,
            "other_K1_rows": OTHER_ROWS,
            "expected_segments_per_batch": segments_per_batch,
            "expected_sampled_segments_per_step_n8": segments_per_batch * 8,
            "expected_greedy_segments_per_step": segments_per_batch,
            "short_segment_gate_pass": stats["below_3s_percent"] <= 5,
            "full_mix_below_3s_percent_lower_bound": sum(length < 3 for length in values)
            / (len(values) + OTHER_ROWS)
            * 100,
            "extra_scorer_calls_per_multisegment_trajectory_N2": count + 1,
        }
    report["train_authorized"] = False
    report["combined_parent_seconds"] = summary([duration for duration, _ in indexed_parents])
    report["named_rm23_parent_seconds"] = summary(named_rm23_parents)
    report["rs6_parent_comparison"] = rs6_parent_comparison(args, durations)
    report["alternatives"] = alternatives(indexed_parents, split)
    output = args.root / "preflight.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {"report": str(output), "variants": report["variants"], "train_authorized": False}, ensure_ascii=False
        ),
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("/root/code/verl"))
    parser.add_argument("--base", required=True)
    parser.add_argument("--root", type=Path, default=Path("/root/segcf-rm23rs-preflight"))
    parser.add_argument("--rs6-root", type=Path, default=Path("/root/segcf-rs6-data"))
    args = parser.parse_args()
    audit(args)


if __name__ == "__main__":
    main()
