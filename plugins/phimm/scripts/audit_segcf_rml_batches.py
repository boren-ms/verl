"""远程复现 rs6 顺序 mix，核对固定1367步的段数、update 与 org 曝光次数。"""

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from prepare_segcf_rml import SOURCES, read_rows, summarize

ENTRIES = [
    ("earnings", False, 24868),
    ("earnings", True, 22481),
    ("fl", False, 2712),
    ("fl", True, 1928),
    ("fisher", False, 25995),
    ("fisher", True, 25994),
    ("noisy_ls", False, 20424),
    ("aishell1", False, 10000),
    ("ml1k", False, 11000),
    ("ml1k", True, 11000),
    ("quartr", False, 9435),
    ("quartr", True, 9219),
]
VARIANTS = [
    ("rs6", 6, 128, 128),
    ("rs10_aligned", 10, 80, 128),
    ("rs20_candidate48", 20, 48, 128),
    ("rs20_aligned44", 20, 44, 128),
    ("rs10_b128", 10, 128, 128),
    ("rs20_b128", 20, 128, 128),
]


def audit(args):
    preflight = json.loads((args.root / "preflight.json").read_text())
    names = {name for name, _, _ in SOURCES}
    source_sizes = {name: details["input_rows"] for name, details in preflight["sources"].items()}
    components = []
    for position, (name, merged, quota) in enumerate(ENTRIES):
        size = quota if merged or name not in source_sizes else source_sizes[name]
        indices = np.random.default_rng(42 + position).permutation(size)[:quota]
        components.append(np.column_stack((np.full(quota, position), indices)))
    mixed = np.concatenate(components)
    mixed = mixed[np.random.default_rng(42).permutation(len(mixed))]
    report = {
        "observed_PST": datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S PST"),
        "note": "固定source配额、HF等价shuffle(seed42)、SequentialSampler、1367完整步；不含失败/过滤；appearance不乘n8",
        "variants": {},
    }
    selections = {}
    appearances = {}
    for variant, count, batch, mini in VARIANTS:
        prefix = mixed[: 1367 * batch]
        positions = prefix[:, 0]
        segment_vector = np.array([count if ENTRIES[position][1] else 1 for position in positions])
        steps = segment_vector.reshape(1367, batch).sum(axis=1)
        updates = np.ceil(steps / mini).astype(int)
        legacy_mini_updates = np.ceil(steps / 128).astype(int)
        report["variants"][variant] = {
            "K": count,
            "batch": batch,
            "ppo_mini_batch_config_candidate": mini,
            "ppo_micro_batch_per_gpu": 4,
            "dynamic_token_budget_per_gpu": 2048,
            "controller_steps": 1367,
            "consumed_parent_rows": len(prefix),
            "segments_per_step": summarize(steps),
            "first6_segments": steps[:6].tolist(),
            "total_segments": int(steps.sum()),
            "sampled_total_segments_n8": int(steps.sum() * 8),
            "optimizer_updates_per_step": dict(Counter(map(str, updates))),
            "total_optimizer_updates": int(updates.sum()),
            "optimizer_updates_if_mini128": dict(Counter(map(str, legacy_mini_updates))),
            "total_optimizer_updates_if_mini128": int(legacy_mini_updates.sum()),
            "sources": {},
            "all_steps_segments": steps.tolist(),
        }
        selections[variant] = {}
        appearances[variant] = {}
        for name in names:
            merged_positions = [index for index, (entry, merged, _) in enumerate(ENTRIES) if entry == name and merged]
            org_positions = [index for index, (entry, merged, _) in enumerate(ENTRIES) if entry == name and not merged]
            selections[variant][name] = Counter(prefix[np.isin(positions, merged_positions), 1].tolist())
            appearances[variant][name] = {
                "merged": np.zeros(source_sizes[name], dtype=np.int64),
                "org": np.zeros(source_sizes[name], dtype=np.int64),
            }
            org_indices = prefix[np.isin(positions, org_positions), 1]
            appearances[variant][name]["org"] += np.bincount(org_indices, minlength=source_sizes[name])
            if variant == "rs6":
                generator_seed = next(seed for entry, _, seed in SOURCES if entry == name)
                rs6_indices = np.random.default_rng(generator_seed).permutation(source_sizes[name])
                for selected, multiplicity in selections[variant][name].items():
                    appearances[variant][name]["merged"][rs6_indices[selected]] += multiplicity
    for name in sorted(names):
        for ordinal, row in enumerate(read_rows(args.root / (name + "_rml_org.jsonl.gz"))):
            indices = json.loads(row["random_merge_metadata_json"])["source_indices"]
            for variant, _, _, _ in VARIANTS:
                if variant == "rs6":
                    continue
                multiplicity = selections[variant][name].get(ordinal, 0)
                if multiplicity:
                    appearances[variant][name]["merged"][indices] += multiplicity
        for variant, _, _, _ in VARIANTS:
            target = appearances[variant][name]["merged"]
            full = target + appearances[variant][name]["org"]
            report["variants"][variant]["sources"][name] = {
                "merged_parent_rows_consumed": sum(selections[variant][name].values()),
                "merged_path_org_appearance_mean": float(target.mean()),
                "full_mix_org_appearance_mean": float(full.mean()),
                "full_mix_org_appearance_p5_p50_p95": np.quantile(full, [0.05, 0.5, 0.95]).tolist(),
                "unique_originals_seen": int((full > 0).sum()),
            }
    (args.root / "batch-audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: {
                    field: value for field, value in variant.items() if field not in {"sources", "all_steps_segments"}
                }
                for key, variant in report["variants"].items()
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/root/segcf-rml-data"))
    audit(parser.parse_args())
