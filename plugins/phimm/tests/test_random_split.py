"""Verify loading-time partitions preserve complete ASR parent samples."""

import json
from pathlib import Path

import datasets
import numpy as np
import pytest
import soundfile as sf
import yaml
from omegaconf import OmegaConf

from recipe.phimm.agentic.dataset import ASRDataset
from recipe.phimm.data.dataset import augment, process_ds
from recipe.phimm.utils.audio import load_audio


def ranges(row):
    return [tuple(float(x.rstrip("%")) for x in path.rsplit("#", 1)[1].split(":")) for path in row["audio_path"]]


def test_random_split_only_changes_paths_with_reproducible_uniform_counts():
    ds = datasets.Dataset.from_list([{"audio_path": f"{i}.wav", "text": f"reference {i}"} for i in range(400)])
    options = {"pre_process": {"random_split": {"count": [2, 3], "seed": 42}}}
    first = augment(ds, **options)
    assert first.to_list() == augment(ds, **options, num_proc=2).to_list()
    counts = [len(row["audio_path"]) for row in first]
    assert set(counts) == {2, 3}
    assert 160 < sum(c == 2 for c in counts) < 240
    for i, row in enumerate(first):
        bounds = ranges(row)
        assert bounds[0][0] == 0 and bounds[-1][1] == 100
        assert all(end > start for start, end in bounds)
        assert all(a[1] == b[0] for a, b in zip(bounds, bounds[1:], strict=False))
        assert {k: v for k, v in row.items() if k != "audio_path"} == {"text": f"reference {i}"}


@pytest.mark.parametrize("duration", [None, 0.5, 1, 2, 3])
def test_random_split_does_not_inspect_duration_or_change_metadata(duration):
    ds = datasets.Dataset.from_list([{"audio_path": "a.wav", "audio_length": duration}])
    row = process_ds(ds, random_split={"count": [3, 3]})[0]
    assert len(row["audio_path"]) == 3
    assert sum(end - start for start, end in ranges(row)) == pytest.approx(100)
    assert {k: v for k, v in row.items() if k != "audio_path"} == {"audio_length": duration}


@pytest.mark.parametrize("source_kind", ["plain", "range", "concatenated", "json"])
def test_fisher_loading_block_preserves_reference_id_and_waveform(tmp_path, source_kind):
    path = tmp_path / "audio.wav"
    wave = np.linspace(-0.9, 0.9, 64000, dtype=np.float32)
    sf.write(path, wave, 16000, subtype="FLOAT")
    config_path = Path(__file__).parents[1] / "src/recipe/phimm/config/data/train_data/rand_split/fisher_rs23.yaml"
    source = yaml.safe_load(config_path.read_text())[0]
    audio_path = str(path)
    expected = wave
    if source_kind == "range":
        audio_path += "#1:3"
        expected = wave[16000:48000]
    elif source_kind == "concatenated":
        audio_path = f"{path};{path}"
        expected = np.concatenate([wave, wave])
    elif source_kind == "json":
        audio_path = json.dumps({"audio_path": str(path), "start": 1, "end": 3})
        expected = wave[16000:48000]
    manifest = tmp_path / "input.jsonl"
    manifest.write_text(json.dumps({"id": "audio", "audio_path": audio_path, "text": "full reference"}) + "\n")
    source["jsonl_paths"] = str(manifest)
    config = OmegaConf.create({"version": 2609, "train_files": "train", "train_data": [source], "val_data": [source]})
    dataset = ASRDataset("train", None, config)
    row = dataset.ds[0]
    assert row["reward_model"]["ground_truth"] == "full reference"
    assert row["extra_info"]["id"] == "audio"
    assert "random_segment_count" not in row["extra_info"]
    parts = [load_audio({"audio_path": p}, min_dur=0)[0] for p in row["audio_path"]]
    np.testing.assert_array_equal(np.concatenate(parts), expected)
    assert len(dataset[0]["asr_segments"]) in (2, 3)


@pytest.mark.parametrize(
    "options",
    [
        {"count": None},
        {"count": [3, 2]},
        {"count": [0, 3]},
        {"count": [2.5, 3]},
    ],
)
def test_invalid_split_settings_fail(options):
    ds = datasets.Dataset.from_list([{"audio_path": "a.wav", "audio_length": 4}])
    with pytest.raises(ValueError):
        process_ds(ds, random_split=options)


def test_min_len_is_not_supported():
    ds = datasets.Dataset.from_list([{"audio_path": "a.wav"}])
    with pytest.raises(TypeError, match="min_len"):
        process_ds(ds, random_split={"min_len": 1})
