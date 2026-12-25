"""核对 rmL 拼接约束、整父参考、冻结切法和 batch 对齐的可行性。"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SPEC = importlib.util.spec_from_file_location("prepare_segcf_rml", SCRIPTS / "prepare_segcf_rml.py")
PREPARE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREPARE)
REPO = Path(__file__).parents[3]


def originals(count=30, seconds=17):
    return [
        {
            "audio_path": f"original-{index}.wav",
            "audio_length": seconds,
            "text": f"参考{index}",
            "language": "English",
            "id": str(index),
        }
        for index in range(count)
    ]


def test_parent_selection_is_reproducible_distinct_and_within_bounds():
    rows = originals()
    first = PREPARE.choose_parent(rows, np.random.default_rng(42))
    second = PREPARE.choose_parent(rows, np.random.default_rng(42))
    assert first == second
    assert len(set(first)) == len(first)
    assert 60 <= sum(rows[index]["audio_length"] for index in first) <= 90


def test_parent_selection_reuses_originals_across_combinations():
    rows = originals(count=4)
    generator = np.random.default_rng(1)
    selections = [PREPARE.choose_parent(rows, generator) for _ in range(3)]
    assert all(set(indices) == set(range(4)) for indices in selections)


def test_fl_shortfall_preserves_all_distinct_originals_without_padding():
    rows = originals(count=3, seconds=2)
    selected = PREPARE.choose_parent(rows, np.random.default_rng(42), allow_short=True)
    assert len(selected) == 3
    with pytest.raises(ValueError, match="60–90"):
        PREPARE.choose_parent(rows, np.random.default_rng(42))


@pytest.mark.parametrize("allow_short", [False, True])
def test_parent_selection_retries_a_greedy_dead_end_before_allowing_shortfall(allow_short):
    rows = originals(count=3)
    for row, seconds in zip(rows, [59, 32, 32], strict=True):
        row["audio_length"] = seconds
    for seed in range(10):
        selected = PREPARE.choose_parent(rows, np.random.default_rng(seed), allow_short=allow_short)
        assert 60 <= sum(rows[index]["audio_length"] for index in selected) <= 90


def test_merge_has_ordered_full_reference_and_no_silence_or_truncation():
    rows = originals()
    row = PREPARE.merge_parent(rows, [3, 1, 4, 2], "earnings", 0, 42)
    assert row["audio_path"] == ";".join(rows[index]["audio_path"] for index in [3, 1, 4, 2])
    assert row["text"] == "参考3 参考1 参考4 参考2"
    assert row["audio_length"] == 68
    assert json.loads(row["random_merge_metadata_json"])["source_indices"] == [3, 1, 4, 2]
    with pytest.raises(ValueError, match="不能重复"):
        PREPARE.merge_parent(rows, [1, 1], "fl", 0, 42)


@pytest.mark.parametrize("count", [10, 20])
def test_whole_parent_split_preserves_reference_and_global_concat_scope(count):
    row = PREPARE.merge_parent(originals(), [3, 1, 4, 2], "earnings", 0, 42)
    boundaries, seconds = PREPARE.split_parent(PREPARE.production_split(REPO), row, 0, count)
    assert len(boundaries) == count
    assert sum(seconds) == pytest.approx(68)
    assert min(seconds) >= 0.6 * 68 / count
    assert row["text"] == "参考3 参考1 参考4 参考2"


def test_rs10_batch80_aligns_but_no_rs20_multiple8_is_within_five_percent():
    rs10 = PREPARE.batch_plan(10)
    rs20 = PREPARE.batch_plan(20)
    assert rs10["batch"] == 80
    assert rs10["within_five_percent"]
    assert rs10["segments_mean"] == pytest.approx(370.46613655)
    assert rs20["batch"] == 48
    assert json.loads(json.dumps(rs20))["batch"] == 48
    assert not rs20["within_five_percent"]
    assert all(abs(candidate["relative_to_rs6"] - 1) > 0.05 for candidate in rs20["adjacent_candidates"])


def test_normalization_rejects_non_org_or_oversize_instead_of_filtering():
    with pytest.raises(ValueError, match="90秒"):
        PREPARE.normalize_original({"audio_path": "long.wav", "text": "完整参考", "audio_length": 100}, {})
    with pytest.raises(ValueError, match="单条"):
        PREPARE.normalize_original({"audio_path": "a.wav;b.wav", "text": "完整参考", "audio_length": 60}, {})
    row = PREPARE.normalize_original({"audio_path": ["a.wav#0%:100%"], "text": "", "audio_length": 2}, {})
    assert row["text"] == ""
    assert row["audio_path"] == "a.wav"


def test_duration_summaries_do_not_gate_rs20_by_old_threshold():
    result = PREPARE.summarize([1, 2, 3, 4, 5])
    assert result["below_2s_percent"] == 20
    assert result["below_3s_percent"] == 40
    assert result["p95"] == pytest.approx(4.8)
