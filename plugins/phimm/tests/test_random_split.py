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
"""Verify loading-time partitions preserve complete ASR parent samples."""

import json
import random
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
from verl.audio_source import audio_spec_source, parse_audio_spec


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


@pytest.mark.parametrize("mode", [None, "uniform"])
def test_uniform_matches_original_bytes_and_rng_calls(monkeypatch, mode):
    sources = ["a.wav", "a.wav#1:3", "a.wav;b.wav", json.dumps({"audio_path": "a.wav", "start": 1, "end": 3})]
    original_random = random.Random
    expected = []
    expected_calls = []
    for index, source in enumerate(sources):
        rng = original_random(42 + index)
        count = rng.randint(2, 30)
        expected_calls.append(("randint", 2, 30))
        cuts = sorted(rng.uniform(0, 100) for _ in range(count - 1))
        expected_calls.extend([("uniform", 0, 100)] * (count - 1))
        bounds = [0.0, *cuts, 100.0]
        spec = parse_audio_spec(source)
        selected_source = audio_spec_source(spec) if spec is not None else source
        if ";" in selected_source:
            selected_source += "#0%:100%"
        paths = []
        for start, end in zip(bounds, bounds[1:], strict=False):
            path = f"{selected_source}#{start:.12g}%:{end:.12g}%"
            if spec is not None:
                settings = {key: value for key, value in spec.items() if key not in {"audio_path", "start", "end"}}
                path = json.dumps({"audio_path": path, **settings})
            paths.append(path)
        expected.append({"audio_path": paths, "text": "unchanged"})

    calls = []

    class RecordingRandom(original_random):
        def randint(self, start, end):
            calls.append(("randint", start, end))
            return super().randint(start, end)

        def uniform(self, start, end):
            calls.append(("uniform", start, end))
            return super().uniform(start, end)

    monkeypatch.setattr(random, "Random", RecordingRandom)
    dataset = datasets.Dataset.from_list([{"audio_path": source, "text": "unchanged"} for source in sources])
    options = {"count": [2, 30], "seed": 42}
    if mode is not None:
        options["mode"] = mode
    actual = process_ds(dataset, random_split=options).to_list()
    assert json.dumps(actual).encode() == json.dumps(expected).encode()
    assert calls == expected_calls


@pytest.mark.parametrize("jitter", [0, 0.2, 0.499999])
def test_even_jitter_order_lengths_and_reloading(jitter):
    dataset = datasets.Dataset.from_list([{"audio_path": f"{index}.wav", "text": "unchanged"} for index in range(311)])
    options = {"count": [20, 30], "mode": "even_jitter", "jitter": jitter, "seed": 42}
    first = process_ds(dataset, random_split=options)
    assert first.to_list() == process_ds(dataset, random_split=options, num_proc=2).to_list()
    assert set(len(row["audio_path"]) for row in first) == set(range(20, 31))
    for row in first:
        partitions = ranges(row)
        step = 100.0 / len(partitions)
        lengths = [end - start for start, end in partitions]
        assert partitions[0][0] == 0 and partitions[-1][1] == 100
        assert all(length > 0 for length in lengths)
        assert all(left[1] == right[0] for left, right in zip(partitions, partitions[1:], strict=False))
        assert all((1 - 2 * jitter) * step - 1e-9 <= length <= (1 + 2 * jitter) * step + 1e-9 for length in lengths)
        assert row["text"] == "unchanged"
        if jitter == 0:
            assert lengths == pytest.approx([step] * len(lengths), abs=1e-9)


@pytest.mark.parametrize("count", [1, 2, 30])
def test_even_jitter_fixed_count(count):
    dataset = datasets.Dataset.from_list([{"audio_path": "a.wav"}])
    row = process_ds(dataset, random_split={"count": [count, count], "mode": "even_jitter"})[0]
    assert len(row["audio_path"]) == count
    assert all(end > start for start, end in ranges(row))


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "typo"},
        {"mode": None},
        *[
            {"mode": "even_jitter", "jitter": value}
            for value in [-0.1, 0.5, 1, True, None, "0.2", float("nan"), float("inf")]
        ],
    ],
)
def test_invalid_mode_and_jitter_fail(options):
    dataset = datasets.Dataset.from_list([{"audio_path": "a.wav"}])
    with pytest.raises(ValueError, match="random_split (mode|jitter)"):
        process_ds(dataset, random_split=options)


@pytest.mark.parametrize(
    "duration,counts",
    [(2, {1}), (5, {1}), (7.999, {1}), (8, {2}), (11.999, {2}), (12, {2, 3}), (15.999, {2, 3}), (16, {2, 3, 4})],
)
def test_duration_guard_bins_reproducibility_and_lower_bound(tmp_path, duration, counts):
    path = tmp_path / "audio.wav"
    sf.write(path, np.zeros(round(duration * 1000)), 1000)
    # Deliberately wrong metadata: the source waveform determines the bin.
    ds = datasets.Dataset.from_list([{"audio_path": str(path), "audio_length": 100, "text": "ref"}] * 120)
    options = {"mode": "even_jitter", "duration_guard": True}
    first = process_ds(ds, random_split=options).to_list()
    assert first == process_ds(ds, random_split=options, num_proc=2).to_list()
    assert {len(row["audio_path"]) for row in first} == counts
    for row in first:
        partitions = ranges(row)
        assert partitions[0][0] == 0 and partitions[-1][1] == 100
        if duration >= 8:
            assert min((end - start) * duration / 100 for start, end in partitions) >= 2.4 - 1e-8
        assert row["text"] == "ref" and row["audio_length"] == 100


def test_duration_guard_uses_selected_audio_range(tmp_path):
    path = tmp_path / "audio.wav"
    sf.write(path, np.zeros(20000), 1000)
    ds = datasets.Dataset.from_list([{"audio_path": f"{path}#3:8"}])
    row = process_ds(ds, random_split={"mode": "even_jitter", "duration_guard": True})[0]
    assert len(row["audio_path"]) == 1
    audio, rate = load_audio({"audio_path": row["audio_path"][0]}, min_dur=0)
    assert len(audio) / rate == 5


@pytest.mark.parametrize("options", [{"mode": "uniform"}, {"mode": "even_jitter", "jitter": 0.21}])
def test_duration_guard_rejects_unsafe_cut_settings(options):
    ds = datasets.Dataset.from_list([{"audio_path": "unused.wav"}])
    with pytest.raises(ValueError, match="duration_guard requires"):
        process_ds(ds, random_split={"duration_guard": True, **options})


def test_duration_guard_count_sampling_is_uniform(monkeypatch):
    monkeypatch.setattr("recipe.phimm.utils.audio.get_audio_duration", lambda source: 16)
    ds = datasets.Dataset.from_list([{"audio_path": "unused.wav"}] * 900)
    rows = process_ds(ds, random_split={"mode": "even_jitter", "duration_guard": True})
    counts = [len(row["audio_path"]) for row in rows]
    assert all(240 < counts.count(n) < 360 for n in (2, 3, 4))


@pytest.mark.parametrize("duration", [7.999, 8, 11.999, 12, 15.999, 16, 24])
def test_duration_guard_frozen_frames_match_source_without_header_reads(tmp_path, monkeypatch, duration):
    path = tmp_path / "audio.wav"
    frames, rate = round(duration * 1000), 1000
    sf.write(path, np.zeros(frames), rate)
    rows = [{"audio_path": str(path), "text": str(i)} for i in range(37)]
    options = {"mode": "even_jitter", "duration_guard": True, "seed": 42}
    expected = process_ds(datasets.Dataset.from_list(rows), random_split=options).to_list()
    frozen = [{**row, "num_samples": frames, "sample_rate": rate, "duration": 999} for row in rows]

    def forbidden_header(source):
        raise AssertionError(f"unexpected header read: {source}")

    monkeypatch.setattr("recipe.phimm.utils.audio.get_audio_duration", forbidden_header)
    actual = process_ds(datasets.Dataset.from_list(frozen), random_split=options).to_list()
    assert [row["audio_path"] for row in actual] == [row["audio_path"] for row in expected]
    assert [{k: v for k, v in row.items() if k != "audio_path"} for row in actual] == [
        {k: v for k, v in row.items() if k != "audio_path"} for row in frozen
    ]


@pytest.mark.parametrize("field", ["duration", "audio_duration"])
def test_duration_guard_duration_metadata_avoids_missing_source(field):
    ds = datasets.Dataset.from_list([{"audio_path": "does-not-exist.wav", field: 16.0}] * 1001)
    options = {"mode": "even_jitter", "duration_guard": True}
    single = process_ds(ds, random_split=options)
    assert single.to_list() == process_ds(ds, random_split={**options, "num_proc": 2}).to_list()
    assert {len(row["audio_path"]) for row in single} == {2, 3, 4}


@pytest.mark.parametrize(
    "metadata",
    [
        {"duration": 0},
        {"duration": float("nan")},
        {"audio_duration": True},
        {"num_samples": 16, "sample_rate": 0},
        {"num_samples": -1, "sample_rate": 1000},
    ],
)
def test_duration_guard_invalid_metadata_fails_without_header_fallback(metadata):
    ds = datasets.Dataset.from_list([{"audio_path": "does-not-exist.wav", **metadata}])
    with pytest.raises(ValueError, match="positive finite"):
        process_ds(ds, random_split={"mode": "even_jitter", "duration_guard": True})


@pytest.mark.parametrize("source", ["a.wav#3:8", "a.wav;b.wav", '{"audio_path":"a.wav","atempo":2}'])
def test_duration_guard_selectors_and_augmentations_keep_source_aware_lookup(monkeypatch, source):
    calls = []

    def duration(path):
        calls.append(path)
        return 5

    monkeypatch.setattr("recipe.phimm.utils.audio.get_audio_duration", duration)
    ds = datasets.Dataset.from_list([{"audio_path": source, "num_samples": 20000, "sample_rate": 1000, "duration": 20}])
    row = process_ds(ds, random_split={"mode": "even_jitter", "duration_guard": True})[0]
    assert calls == [source] and len(row["audio_path"]) == 1
