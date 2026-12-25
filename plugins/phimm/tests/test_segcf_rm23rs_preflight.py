"""核对只读 rm23 门检的统计、冻结切法和停止标志。"""

import importlib.util
import random
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts/preflight_segcf_rm23rs.py"
SPEC = importlib.util.spec_from_file_location("preflight_segcf_rm23rs", SCRIPT)
PREFLIGHT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREFLIGHT)
REPO = Path(__file__).parents[3]


def test_summary_uses_strict_three_second_gate_and_percentiles():
    result = PREFLIGHT.summary([1, 2, 3, 4, 5])
    assert result["n"] == 5
    assert result["mean"] == 3
    assert result["p5"] == pytest.approx(1.2)
    assert result["p50"] == 3
    assert result["p95"] == pytest.approx(4.8)
    assert result["below_3s_percent"] == 40


@pytest.mark.parametrize("count", [1, 2, 6, 10, 20])
def test_production_split_matches_rs6_random_call_order_and_preserves_reference(count):
    split = PREFLIGHT.production_split(REPO)
    row = {"audio_path": "first.wav#1:5;second.wav#2:8", "text": "完整父参考"}
    candidate = split(PREFLIGHT.OneRow(row, 7), count=[count, count], mode="even_jitter", jitter=0.2, seed=42)
    generator = random.Random(49)
    generator.randint(count, count)
    expected = [
        0,
        *[index * 100 / count + generator.uniform(-0.2, 0.2) * 100 / count for index in range(1, count)],
        100,
    ]
    bounds = [tuple(map(float, path.rsplit("#", 1)[1].replace("%", "").split(":"))) for path in candidate["audio_path"]]
    assert [bounds[0][0], *[end for _, end in bounds]] == pytest.approx(expected)
    assert candidate["text"] == row["text"]
    assert len(candidate["audio_path"]) == count
    assert all(path.startswith(row["audio_path"] + "#0%:100%#") for path in candidate["audio_path"])


@pytest.mark.parametrize("count", [10, 20])
def test_five_times_K_parent_guarantees_three_second_segments(count):
    split = PREFLIGHT.production_split(REPO)
    for index in range(100):
        lengths = PREFLIGHT.segment_lengths(split, 5 * count, index, count)
        assert sum(lengths) == pytest.approx(5 * count)
        assert min(lengths) >= 3


def test_alternatives_do_not_hide_short_original_parents():
    result = PREFLIGHT.alternatives([(1, 0), (50, 1)], PREFLIGHT.production_split(REPO))
    assert result["fixed_K"]["1"]["below_3s_percent"] == 50
    assert result["adaptive_K_floor_parent_over_5_cap20"]["K_counts"] == {"1": 1, "10": 1}
    assert result["adaptive_K_floor_parent_over_5_cap20"]["segment_seconds"]["below_3s_percent"] == pytest.approx(
        100 / 11
    )
    assert result["remerge_minimum_parent_seconds_for_guaranteed_3s"] == {"10": 50, "20": 100}


def test_source_paths_come_from_named_base_and_retain_rs6_org_fallbacks():
    earnings = PREFLIGHT.source_uris(REPO, "ce0a0a550fcd6bd162ae3d8d950ace0caf20c737", "earnings")
    assert len(earnings) == 5
    assert all("earnings_short_random_merge23_context_v1" in path for path in earnings)
    assert PREFLIGHT.source_uris(REPO, "HEAD", "quartr")[0].endswith("quartr_b2_1st74_org.jsonl")
    assert PREFLIGHT.source_uris(REPO, "HEAD", "ml1k")[0].endswith("train_1k.jsonl")
