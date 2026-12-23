#!/usr/bin/env python3
# Copyright 2026 Bo Ren
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Prepare First74 original/SC23 manifests with >=1-second audio chunks.

Uses the same normalized fields and whole-reference policy as split/earnings_*.yaml.
Run in the repo's .venv; the audio bytes remain unchanged on Orange.
"""

import argparse
import hashlib
import json
import random
import sys
import types
from collections import Counter
from pathlib import Path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[3]
    # Data-only preparation does not need verl's eager Ray/Torch initialization.
    package = types.ModuleType("verl")
    package.__path__ = [str(repo / "verl")]
    sys.modules.setdefault("verl", package)
    sys.path.insert(0, str(repo / "plugins/phimm/src"))
    from datasets import disable_progress_bars

    from recipe.phimm.data.dataset import jsonl_dataset, process_ds
    from recipe.phimm.tools.random_segment import _segment_fractions

    disable_progress_bars()
    prefix = "az://orngwus2cresco/data/speech/users/qimiao/EarningsCall_Quartr_FY27_Batch2_Partial_First74/"
    ds = process_ds(
        jsonl_dataset(str(args.input)),
        path_map={"field": "audio_path", "src_part": "audio/", "dst_part": prefix + "audio/"},
        rename_fields={"mappings": {"text": "display_ne_tagged"}},
        clean_tagged_text={},
    )
    original, segmented = [], []
    excluded = []
    for row in ds:
        duration, path = row["audio_length"], row["audio_path"]
        if duration < 1:
            excluded.append(row["id"])
            continue
        common = {
            "id": row["id"],
            "text": row["text"],
            "audio_length": duration,
            "keywords": row["keywords"],
            "language": "English",
            "earnings_original_source": "quartr_b2_1st74",
        }
        original.append(
            {**common, "audio_path": [path + "#0%:100%"], "random_segment_count": 1, "earnings_variant": "original"}
        )
        if duration < 2:
            continue
        rng = random.Random(42 + int(hashlib.sha256(path.encode()).hexdigest()[:16], 16))
        count = rng.randint(2, 3)
        if duration < count:
            count = 2
        fractions = _segment_fractions(rng, count, 1 / duration)
        bounds = [0.0]
        for fraction in fractions[:-1]:
            bounds.append(bounds[-1] + fraction * 100)
        bounds.append(100.0)
        segmented.append(
            {
                **common,
                "audio_path": [f"{path}#{a:.12g}%:{b:.12g}%" for a, b in zip(bounds, bounds[1:], strict=False)],
                "random_segment_count": count,
                "earnings_variant": "segmented",
            }
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats = {
        "input_sha256": sha256(args.input),
        "input_records": len(ds),
        "original_delivery": prefix + "quartr_b2_1st74.jsonl",
        "excluded_under_1s_ids": excluded,
        "original_only_under_2s": len(original) - len(segmented),
        "seed": "42 + int(sha256(normalized_audio_path).hexdigest()[:16], 16)",
        "min_chunk_seconds": 1,
        "partition_policy": "Sample 2 or 3 chunks uniformly; use 2 when duration <3s. "
        "Repository _segment_fractions with minimum fraction 1/audio_length. "
        "Full original reference and keywords retained per parent; no audio bytes rewritten.",
        "metadata_policy": "Match earnings_org/sc23 schema. Original review/edit metadata retained in delivery JSONL.",
        "manifests": {},
    }
    for suffix, rows in [("org", original), ("sc23", segmented)]:
        target = args.output_dir / f"quartr_b2_1st74_{suffix}.jsonl"
        with target.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        loaded = jsonl_dataset(str(target))
        assert len(loaded) == len(rows)
        assert all(a == b for a, b in zip(rows, loaded, strict=True))
        stats["manifests"][target.name] = {
            "records": len(rows),
            "sha256": sha256(target),
            "hours": sum(row["audio_length"] for row in rows) / 3600,
            "segment_counts": dict(Counter(row["random_segment_count"] for row in rows)),
        }
    (args.output_dir / "preparation.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if k != "excluded_under_1s_ids"}, indent=2))


if __name__ == "__main__":
    main()
