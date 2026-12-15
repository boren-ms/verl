"""sc4 等价复现的关键约束；不读取实际训练数据或使用 GPU。"""

import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "prepare_segcf_sc4", Path(__file__).resolve().parents[1] / "scripts/prepare_segcf_sc4.py"
)
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


@pytest.mark.parametrize("duration,count", [(1.0, 1), (1.99, 1), (2.0, 2), (3.99, 3), (4.0, 4), (29.3, 4)])
def test_short_audio_reduces_count_without_dropping_reference_or_coverage(duration, count):
    original = {
        "id": "recording",
        "audio_path": ["az://bucket/audio.wav#10:40"],
        "text": "the the EUR 20 million you know",
        "audio_length": duration,
        "language": "English",
    }
    result = prepare.partition(original, replica=0, seed=prepare.SEED)
    parts = prepare.segment_lengths(result)
    assert len(parts) == count
    assert min(parts) >= 1 - 1e-10
    assert sum(parts) == pytest.approx(duration)
    assert all(path.startswith("az://bucket/audio.wav#10:40#") for path in result["audio_path"])
    assert result["text"] == original["text"]
    assert result["original_id"] == original["id"]
    assert result["id"] == original["id"] + "__sc4__r0"
    assert result["language"] == original["language"]


def test_independent_replicas_are_reproducible_and_input_order_independent():
    original = {"audio_path": "az://bucket/audio.wav", "text": "original", "audio_length": 20.0}
    first = prepare.partition(original, 0, prepare.SEED)
    other_parent = {**original, "audio_path": "az://bucket/other.wav"}
    prepare.partition(other_parent, 0, prepare.SEED)
    assert prepare.partition(original, 0, prepare.SEED) == first
    assert prepare.partition(original, 1, prepare.SEED)["audio_path"] != first["audio_path"]
    assert prepare.partition(original, 0, prepare.SEED + 1)["audio_path"] != first["audio_path"]


def test_too_short_original_fails_instead_of_silently_excluding_it():
    with pytest.raises(ValueError, match="不足 1 秒"):
        prepare.partition({"audio_path": "clip.wav", "audio_length": 0.99}, 0, prepare.SEED)


def test_approved_short_clip_is_kept_whole_without_permitting_other_exceptions():
    row = {"id": prepare.APPROVED_SHORT_ID, "audio_path": "clip.wav", "audio_length": 0.432, "text": "原参考"}
    result = prepare.partition(row, 0, prepare.SEED, allow_approved_short_clip=True)
    assert result["audio_path"] == ["clip.wav#0%:100%"]
    assert result["text"] == row["text"]
    assert result["approved_subsecond_exception"]
    with pytest.raises(ValueError):
        prepare.partition({**row, "id": "another"}, 0, prepare.SEED, allow_approved_short_clip=True)
    with pytest.raises(ValueError):
        prepare.partition({**row, "audio_length": 0.5}, 0, prepare.SEED, allow_approved_short_clip=True)


@pytest.mark.parametrize(
    "paths",
    [
        ["clip.wav#0%:30%", "clip.wav#40%:100%"],
        ["clip.wav#0%:60%", "clip.wav#50%:100%"],
        ["clip.wav#0%:50%", "other.wav#50%:100%"],
        ["clip.wav#0%:99%"],
    ],
)
def test_audit_rejects_gaps_overlap_wrong_parent_and_missing_tail(paths):
    with pytest.raises(ValueError):
        prepare.segment_lengths({"audio_path": paths, "audio_length": 20.0})


def test_generated_gzip_bytes_are_deterministic(tmp_path):
    rows = [{"text": "保留完整参考", "audio_path": ["clip.wav#0%:100%"]}]
    first, second = tmp_path / "first.jsonl.gz", tmp_path / "second.jsonl.gz"
    prepare.save_rows(first, rows)
    prepare.save_rows(second, rows)
    assert first.read_bytes() == second.read_bytes()
    assert prepare.read_rows(first) == rows
    with pytest.raises(FileExistsError):
        prepare.save_rows(first, rows)


def test_original_manifest_seconds_selectors_and_reproduction_percentages_agree():
    seconds = {
        "audio_path": ["clip.wav#0%:100%#0:3.33333", "clip.wav#0%:100%#3.33333:"],
        "audio_length": 10.0,
        "random_segment_count": 2,
    }
    percent = {
        "audio_path": ["clip.wav#0%:33.3333%", "clip.wav#33.3333%:100%"],
        "audio_length": 10.0,
        "random_segment_count": 2,
    }
    assert prepare.segment_lengths(seconds) == pytest.approx(prepare.segment_lengths(percent))
