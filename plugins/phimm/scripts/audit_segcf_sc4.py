#!/usr/bin/env python3
"""远程 CPU 审计 sc4 全清单、实际 mix 抽样、父参考和十条待逐条核对样本。"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from prepare_segcf_sc4 import APPROVED_SHORT_ID, original_source, read_rows, save_json, sha256, sources, summarize

# source_index 与冻结 N0/N1 的 data.mix[0].datasource 顺序一致。
ENTRIES = [
    ("earnings", "published/earnings_sc4_2x_euros.jsonl.gz", "inputs/earnings_sc23.jsonl", 22481, 43),
    ("fl", "inputs/fl_sc4_2x.jsonl.gz", "inputs/fl_sc23.jsonl", 1928, 45),
    ("fisher", "inputs/fisher_sc4_2x.jsonl.gz", "inputs/fisher_sc23.jsonl", 25994, 47),
    ("quartr", "published/quartr_b2_1st74_sc4_2x.jsonl.gz", "inputs/quartr_sc23.jsonl", 9219, 53),
    ("ml1k", "published/multilingual_1k_sc4_2x.jsonl.gz", "inputs/ml1k_sc23.jsonl", 11000, 51),
]


def parent_source(row):
    value = sources(row)[0]
    value = re.sub(r"#[\d.eE+-]+%?:[\d.eE+-]*%?$", "", value)
    return value.removesuffix("#0%:100%")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    output = root / "published"
    report, examples = {}, []
    for source, new_path, old_path, budget, seed in ENTRIES:
        candidate_path, baseline_path = root / new_path, root / old_path
        candidate, baseline = read_rows(candidate_path), read_rows(baseline_path)
        assert len(candidate) >= budget and len(baseline) >= budget, (source, len(candidate), len(baseline), budget)
        assert len({row["id"] for row in candidate}) == len(candidate), source
        durations = {parent_source(row): row["audio_length"] for row in candidate}
        # ml1k sc23 没有 audio_length；从相同原音频的新清单 header 测量结果配回，避免重复远程读。
        for row in baseline:
            if row.get("audio_length") is None:
                row["audio_length"] = durations[parent_source(row)]
        indices = np.random.default_rng(seed).permutation(len(candidate))[:budget].tolist()
        selected = [candidate[index] for index in indices]
        baseline_indices = np.random.default_rng(seed).permutation(len(baseline))[:budget].tolist()
        baseline_selected = [baseline[index] for index in baseline_indices]
        parent_counts = Counter(parent_source(row) for row in selected)
        stats = summarize(candidate)
        if source == "ml1k":
            approved = [row for row in candidate if row.get("original_id") == APPROVED_SHORT_ID]
            assert len(approved) == 2 and all(len(sources(row)) == 1 for row in approved)
            assert all(abs(row["audio_length"] - 0.432) < 1e-9 for row in approved)
            assert stats["segments_below_1s"] == 2
            old_short = [row for row in baseline if parent_source(row) == parent_source(approved[0])]
            assert len(old_short) == 1
            short_comparison = {
                "id": APPROVED_SHORT_ID,
                "duration": 0.432,
                "sc23_K": len(sources(old_short[0])),
                "sc4_K": 1,
                "sc23_audio_path": sources(old_short[0]),
                "sc4_audio_path": sources(approved[0]),
                "same_full_reference": old_short[0]["text"] == approved[0]["text"],
                "both_K1_unchanged": len(sources(old_short[0])) == 1,
            }
            save_json(output / "ml1k-short-clip-comparison.json", short_comparison)
        else:
            assert stats["segments_below_1s"] == 0, (source, stats)
        info = {
            "baseline_manifest": str(baseline_path),
            "baseline_sha256": sha256(baseline_path),
            "sc4_manifest": str(candidate_path),
            "sc4_sha256": sha256(candidate_path),
            "sc23_full": summarize(baseline),
            "sc23": summarize(baseline_selected),
            "sc4_full": stats,
            "sc4_selected": summarize(selected),
            "mix_budget": budget,
            "mix_source_seed": seed,
            "selected_unique_parents": len(parent_counts),
            "selected_parent_multiplicity": {str(k): v for k, v in Counter(parent_counts.values()).items()},
            "selected_row_indices": indices,
            "baseline_selected_row_indices": baseline_indices,
        }
        if source in ("quartr", "ml1k"):
            parents_path = root / ("inputs/quartr_parents.jsonl.gz" if source == "quartr" else "inputs/ml1k_org.jsonl")
            parents = read_rows(parents_path)
            by_path = {original_source(row): row for row in parents}
            assert len(by_path) == len(parents)
            counts = Counter()
            for row in candidate:
                path = parent_source(row)
                parent = by_path[path]
                assert row["text"] == parent["text"]
                assert row.get("language") == parent.get("language")
                assert row["original_audio_path"] == sources(parent)[0]
                assert row["original_id"] == parent.get("id")
                counts[path] += 1
            assert set(counts) == set(by_path)
            assert set(counts.values()) == {2}
            info.update(
                all_original_audio_and_reference_matched=True,
                independent_views_per_parent=2,
                reproduction=True,
                original_generator=False,
                parents_sha256=sha256(parents_path),
            )
        elif source == "earnings":
            raw = read_rows(root / "inputs/earnings_sc4_2x.jsonl.gz")
            transform = json.loads((root / "inputs/transformation.json").read_text())
            pattern = re.compile(transform["regex"], transform["flags"])
            assert len(raw) == len(candidate)
            for before, after in zip(raw, candidate, strict=True):
                assert {**before, "text": pattern.sub(lambda m: m["amount"] + " euros", before["text"])} == after
            info.update(all_fields_except_frozen_EUR_text_unchanged=True, reproduction=False)
        else:
            info.update(existing_sc4_manifest_unchanged=True, reproduction=False)
        # 每个来源挑最短、最长 parent 各一条，以覆盖短条目减段和长条目随机切点。
        example_rows = [
            min(selected, key=lambda row: row["audio_length"]),
            max(selected, key=lambda row: row["audio_length"]),
        ]
        for row in example_rows:
            parts = summarize([row])
            examples.append(
                {
                    "source": source,
                    "id": row["id"],
                    "original_id": row.get("original_id"),
                    "parent": parent_source(row),
                    "audio_length": row["audio_length"],
                    "K": len(sources(row)),
                    "audio_path": sources(row),
                    "text": row["text"],
                    "language": row.get("language"),
                    "statistics": parts,
                    "scope": "完整父参考与切分覆盖逐条核对；没有段参考，不声称词时戳或人工听审",
                }
            )
        report[source] = info
    save_json(
        output / "data-audit.json",
        {
            "script_sha256": sha256(__file__),
            "sources": report,
            "sampling": "numpy.default_rng(42+source_index).permutation(N)[:budget]；对应训练 mix 的 HF shuffle",
            "note": "2x 清单按固定配额抽样，实际 parent 覆盖和重复率列出；与原 sc23 的样本身份不完全相同",
        },
    )
    save_json(output / "ten-examples.json", examples)
    lines = [
        "# 五来源 sc23 与 sc4 数据审计",
        "",
        "所有分位数单位为秒；K 占比单位为 %。sc4_full 是完整清单，sc4_selected 为训练配额实际抽样。",
        "",
        "| 来源 | 版本 | 行数 | K1 % | K2 % | K3 % | K4 % | 段长 p10 | p50 | p90 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for source, info in report.items():
        for version in ("sc23_full", "sc23", "sc4_full", "sc4_selected"):
            stats = info[version]
            cells = [source, version, str(stats["rows"])] + [f"{stats['K_percent'][str(k)]:.3f}" for k in range(1, 5)]
            cells += [f"{stats['segment_seconds'][f'p{p}']:.4f}" for p in (10, 50, 90)]
            lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "Quartr 与 ml1k 为等价复现版，seed=20261215；"
        "Earnings/FL/Fisher 保留旧 sc4 切点，Earnings 另存冻结 EUR 文本处理副本。",
        "",
        "两个独立随机视图按原固定配额抽样会改变 parent 覆盖率；完整选中索引及 parent 重复率在 data-audit.json。",
        "",
        "十条逐条核对材料在 ten-examples.json；这些是完整父参考，不能据此声称每段拥有独立对齐参考。",
    ]
    with (output / "data-audit.md").open("x") as stream:
        stream.write("\n".join(lines) + "\n")
    print(json.dumps({"五来源审计通过": True, "来源": list(report), "抽查材料条数": len(examples)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
