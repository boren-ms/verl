"""远程回读全部 Orange 父清单，核对行数/SHA，并计算汇总分布。"""

import json
from collections import Counter
from pathlib import Path

import blobfile as bf
from legacy_helpers import SOURCES, cached, digest, read_rows
from prepare_rm10m import summarize

ROOT = Path("/work/rm10m")
URI = "az://orngwus2cresco/data/boren/data/Training/random_merge_10m_segcf_20261225_v1/"
OUTPUT = "az://orngwus2cresco/data/boren/outputs/v2611/rm10m-prep-20261225/parent-summary.json"


def main():
    cache = ROOT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    lengths, components, words = [], [], []
    files = {}
    total_draws = 1367 * 128
    target_parents = sum(quota for _, quota, _ in SOURCES)
    for name, quota, _ in SOURCES:
        uri = URI + name + "_rml_org.jsonl.gz"
        path = cached(uri, cache)
        count = 0
        fingerprints = set()
        source_lengths, source_counts, source_words = [], [], []
        for row in read_rows(path):
            count += 1
            assert 600 <= row["audio_length"] <= 660
            metadata = json.loads(row["random_merge_metadata_json"])
            assert row["text"] == " ".join(metadata["source_references"])
            assert row["audio_path"] == ";".join(metadata["source_paths"])
            assert len(metadata["source_paths"]) == len(set(metadata["source_paths"]))
            fingerprints.add(row["audio_path"])
            source_lengths.append(row["audio_length"])
            source_counts.append(row["random_merge_count"])
            source_words.append(len(row["text"].split()))
        assert count == quota == len(fingerprints)
        lengths.extend(source_lengths)
        components.extend(source_counts)
        words.extend(source_words)
        files[name] = {
            "uri": uri,
            "sha256": digest(path),
            "bytes": path.stat().st_size,
            "rows_read_back": count,
            "distinct_ordered_parents": len(fingerprints),
            "parent_seconds": summarize(source_lengths),
            "components_per_parent": summarize(source_counts),
            "parent_words": summarize(source_words),
            "component_histogram": dict(Counter(source_counts)),
        }
        print(
            json.dumps({"source": name, "rows_read_back": count, "sha256": files[name]["sha256"]}, ensure_ascii=False),
            flush=True,
        )
    result = {
        "files": files,
        "combined_parent_seconds": summarize(lengths),
        "combined_components_per_parent": summarize(components),
        "combined_parent_words": summarize(words),
        "combined_component_histogram": dict(Counter(components)),
        "finite_distinct_manifest_parents": target_parents,
        "all_draws_over_only_rm10m_manifest": total_draws / target_parents,
        "all_draws_over_full_unchanged_mix": total_draws / 175056,
        "reuse_note": "前者假设174976次抽取全部落在RM10M父清单，仅作题设分母对照；实际mix保留104434条K1。",
        "all_possible_combinations": "未穷举；70622是本批实际唯一有序组合数量，不是随机拼接空间上限。",
    }
    output = ROOT / "parent-summary.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    bf.copy(str(output), OUTPUT)


if __name__ == "__main__":
    main()
# SPDX-License-Identifier: Apache-2.0
