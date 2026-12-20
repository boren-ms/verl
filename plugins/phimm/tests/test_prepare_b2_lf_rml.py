"""核对 b2 父录音的相邻顺序、时长边界与拒绝条件。"""

import runpy
from pathlib import Path

import pytest


@pytest.fixture
def candidates():
    return runpy.run_path(str(Path(__file__).parents[1] / "scripts/prepare_b2_2nd33_lf_rml.py"))["make_candidates"]


def row(index, seconds=25, event="1"):
    return {
        "id": f"event_{event}_seg{index}",
        "event_id": event,
        "text": str(index),
        "audio_path": f"audio-{index}.wav",
        "audio_length": seconds,
    }


def test_adjacent_original_order_without_crossing_events(candidates):
    original = [row(3), row(1), row(2), row(0, event="2")]
    parents, rejected = candidates(original)
    assert len(parents) == 1
    assert [index for index, _ in parents[0][1]] == [0, 1, 2]
    assert [part["id"] for _, part in parents[0][1]] == ["event_1_seg3", "event_1_seg1", "event_1_seg2"]
    assert rejected == {"over_90s": 0, "event_tail_below_60s": 3}


def test_exact_boundaries_and_overshoot(candidates):
    parents, rejected = candidates([row(0, 30), row(1, 30), row(2, 61), row(3, 29)])
    assert [sum(part["audio_length"] for _, part in pieces) for _, pieces in parents] == [60, 61]
    assert rejected == {"over_90s": 1, "event_tail_below_60s": 1}
    parents, _ = candidates([row(0, 59), row(1, 31)])
    assert sum(part["audio_length"] for _, part in parents[0][1]) == 90


@pytest.mark.parametrize("seconds", [0, -1, float("nan"), float("inf")])
def test_invalid_duration_rejected(candidates, seconds):
    with pytest.raises(ValueError, match="时长"):
        candidates([row(0, seconds)])


def test_duplicate_ids_rejected(candidates):
    with pytest.raises(ValueError, match="重复"):
        candidates([row(0), row(0)])


def test_source_id_formats(candidates):
    first, second = row(0, 30), row(1, 30)
    first["id"], second["id"] = "event_1_chunk_001_seg0", "event_1_seg1_part0"
    assert len(candidates([first, second])[0]) == 1


def test_wrong_event_rejected(candidates):
    original = row(0)
    original["event_id"] = "2"
    with pytest.raises(ValueError, match="原始场会顺序"):
        candidates([original])
