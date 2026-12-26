"""验证数据构造与实际切分契约，不加载模型或使用 GPU。"""

import ast
import json
import subprocess
from pathlib import Path

import numpy as np
from legacy_helpers import DATASET, RS6, SOURCES, production_split
from prepare_rm10m import choose_parent, merge_parent, split_parent

REPO = Path(__file__).resolve().parents[3]


def test_parent_integrity_and_exact_partition():
    originals = [
        {
            "audio_path": f"input-{index}.wav",
            "text": f"word{index}",
            "audio_length": 2.5 + index % 29,
            "language": "English",
            "id": str(index),
        }
        for index in range(250)
    ]
    rng = np.random.default_rng(20261261)
    split = production_split(REPO)
    for ordinal in range(1000):
        indices = choose_parent(originals, rng)
        row = merge_parent(originals, indices, "test", ordinal, 20261261)
        assert 600 <= row["audio_length"] <= 660
        assert len(indices) == len(set(indices))
        assert row["text"] == " ".join(originals[index]["text"] for index in indices)
        assert row["audio_path"].split(";") == [originals[index]["audio_path"] for index in indices]
        assert json.loads(row["random_merge_metadata_json"])["source_indices"] == indices
        for count in (10, 20):
            cuts, durations = split_parent(split, row, ordinal, count)
            assert abs(sum(durations) - row["audio_length"]) < 1e-8
            assert len(cuts) == count


def test_historical_split_and_source_budgets_are_unchanged():
    historical = subprocess.check_output(["git", "show", f"{RS6}:{DATASET}"], cwd=REPO, text=True)
    current = (REPO / DATASET).read_text()

    def function(source):
        return ast.dump(
            next(
                node
                for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef) and node.name == "random_split"
            )
        )

    assert function(historical) == function(current)
    assert [quota for _, quota, _ in SOURCES] == [22481, 25994, 9219, 11000, 1928]


# SPDX-License-Identifier: Apache-2.0
