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
"""Dataset audio_augment blocks assign requirements without reading audio."""

import json

import numpy as np
import pytest
from datasets import Dataset
from omegaconf import OmegaConf

from recipe.phimm.agentic.dataset import ASRDataset
from recipe.phimm.data.dataset import process_ds
from recipe.phimm.utils.audio import load_raw_audio


def test_block_samples_fixed_parameters_reproducibly_across_workers():
    data = Dataset.from_list([{"audio_path": ["first.wav", "second.wav"], "id": index} for index in range(4)])
    settings = {
        "seed": 17,
        "aresample": [8000, 16000],
        "snr": [-5, 5],
        "aecho": {"delays": [250, 500], "decays": [0.6, 0.85]},
    }
    first = process_ds(data, audio_augment=settings)
    parallel = process_ds(data, audio_augment={**settings, "num_proc": 2})
    assert first.to_list() == parallel.to_list()
    assert first.to_list() == process_ds(data, audio_augment=settings).to_list()
    assert first.to_list() != process_ds(data, audio_augment={**settings, "seed": 18}).to_list()
    delays = []
    for row in first:
        for source in row["audio_path"]:
            for value, low, high in [
                (source["aresample"], 8000, 16000),
                (source["snr"], -5, 5),
                (source["aecho"]["delays"], 250, 500),
                (source["aecho"]["decays"], 0.6, 0.85),
            ]:
                assert isinstance(value, int | float)
                assert low <= value <= high
            assert isinstance(source["aresample"], int)
            delays.append(source["aecho"]["delays"])
    assert len(set(delays)) == 8


def test_mapped_echo_load_reuses_draw_without_sampling(tmp_path, monkeypatch):
    import soundfile as sf

    path = tmp_path / "impulse.wav"
    waveform = np.zeros(16000, dtype=np.float32)
    waveform[0] = 0.5
    sf.write(path, waveform, 16000, subtype="FLOAT")
    data = Dataset.from_list([{"audio_path": str(path)}])
    source = process_ds(
        data,
        audio_augment={"aecho": {"delays": [250, 500], "decays": [0.6, 0.85]}},
    )[0]["audio_path"][0]

    def forbid_sampling(*args, **kwargs):
        raise AssertionError("Loading mapped echo must not sample parameters")

    monkeypatch.setattr(np.random, "uniform", forbid_sampling)
    monkeypatch.setattr(np.random, "randint", forbid_sampling)
    first, rate = load_raw_audio({"audio_path": source})
    second, second_rate = load_raw_audio({"audio_path": source})
    assert rate == second_rate == 16000
    np.testing.assert_array_equal(first, second)
    echo_index = np.flatnonzero(first[1:])[0] + 1
    assert echo_index == pytest.approx(source["aecho"]["delays"] * 16, abs=1)


@pytest.mark.parametrize(
    "paths",
    ["clip.wav#1:2", ["first.wav", "second.zip!12:34#0:1"]],
)
@pytest.mark.parametrize("json_encoded", [False, True])
def test_audio_augment_block_wraps_paths_and_preserves_metadata(paths, json_encoded):
    originals = paths if isinstance(paths, list) else [paths]
    if json_encoded:
        paths = (
            [json.dumps({"audio_path": path}) for path in originals]
            if isinstance(paths, list)
            else json.dumps({"audio_path": paths})
        )
    data = Dataset.from_list([{"audio_path": paths, "text": "reference", "id": "original"}])

    actual = process_ds(data, audio_augment={"aresample": 44100})[0]

    wrapped = actual["audio_path"]
    assert wrapped == [{"audio_path": path, "aresample": 44100} for path in originals]
    assert actual["text"] == "reference"
    assert actual["id"] == "original"
    assert data[0]["audio_path"] == paths


@pytest.mark.parametrize("field", ["audio_file", "audio_chunk"])
@pytest.mark.parametrize("mixed_paths", [False, True])
def test_audio_augment_uses_loader_field_priority_and_retains_legacy_references(field, mixed_paths):
    legacy = "source.audios:400:76"
    rows = [{field: legacy, "text": "reference"}]
    if mixed_paths:
        rows = [
            {"audio_path": "preferred.wav#1:2", field: "unused.wav", "text": "first"},
            {"audio_path": None, **rows[0]},
        ]
    data = Dataset.from_list(rows)

    actual = process_ds(data, audio_augment={"seed": 17, "snr": [-5, 5]})

    expected = ["preferred.wav#1:2", legacy] if mixed_paths else [legacy]
    for row, path in zip(actual, expected, strict=True):
        assert row["audio_path"][0]["audio_path"] == path
        assert -5 <= row["audio_path"][0]["snr"] <= 5
    assert actual[field] == data[field]
    assert actual["text"] == data["text"]
    assert data.to_list() == rows


def test_audio_augment_updates_existing_json_and_preserves_path_selectors():
    original = json.dumps({"audio_path": "original.wav#1:3#0%:50%", "aresample": 44100})
    data = Dataset.from_list([{"audio_path": original}])

    once = process_ds(data, audio_augment={"aresample": 8000})
    twice = process_ds(once, audio_augment={"aresample": 8000})

    assert once.to_list() == twice.to_list()
    assert once[0]["audio_path"] == [{"audio_path": "original.wav#1:3#0%:50%", "aresample": 8000}]


def test_empty_audio_augment_block_wraps_plain_paths_but_retains_existing_settings():
    data = Dataset.from_list(
        [{"audio_path": ["plain.wav", json.dumps({"audio_path": "other.wav", "aresample": 8000})]}]
    )
    paths = process_ds(data, audio_augment={})[0]["audio_path"]
    assert paths == [
        {"audio_path": "plain.wav", "aresample": None},
        {"audio_path": "other.wav", "aresample": 8000},
    ]


@pytest.mark.parametrize(
    "requirements", [{"aresample": 0}, {"aresample": True}, {"noise": 0.1}, {"audio_path": "replacement.wav"}]
)
def test_invalid_audio_augment_block_fails_on_empty_dataset(requirements):
    with pytest.raises(ValueError):
        process_ds(Dataset.from_dict({"audio_path": []}), audio_augment=requirements)


def test_audio_augment_follows_path_mapping_and_field_rename():
    data = Dataset.from_list([{"source": "old/clip.wav"}])
    result = process_ds(
        data,
        path_map={"field": "source", "src_part": "old/", "dst_part": "new/"},
        rename_fields={"mappings": {"audio_path": "source"}},
        audio_augment={"aresample": 8000},
    )
    assert result[0]["audio_path"] == [{"audio_path": "new/clip.wav", "aresample": 8000}]


def test_audio_augment_updates_existing_dictionaries_idempotently():
    data = Dataset.from_list([{"audio_path": [{"audio_path": "clip.wav", "aresample": 8000, "start": 0, "end": -1}]}])
    once = process_ds(data, audio_augment={"aresample": 44100})
    twice = process_ds(once, audio_augment={"aresample": 44100})
    assert once.to_list() == twice.to_list()
    assert once[0]["audio_path"] == [{"audio_path": "clip.wav", "aresample": 44100, "start": 0, "end": -1}]


def test_flat_block_updates_start_and_retains_existing_end():
    data = Dataset.from_list([{"audio_path": [{"audio_path": "clip.wav", "start": 1, "end": 3}]}])
    result = process_ds(data, audio_augment={"aresample": 44100, "start": 0})
    assert result[0]["audio_path"] == [{"audio_path": "clip.wav", "aresample": 44100, "start": 0, "end": 3}]
    restored = process_ds(result, audio_augment={"start": "10%", "end": "-10%"})
    assert restored[0]["audio_path"] == [{"audio_path": "clip.wav", "aresample": 44100, "start": "10%", "end": "-10%"}]


def test_plain_and_structured_sources_mix_and_load_at_their_own_rates(tmp_path):
    import numpy as np
    import soundfile as sf

    wav = tmp_path / "audio.wav"
    sf.write(wav, np.zeros(16000, dtype=np.float32), 16000)
    sources = []
    for index in range(2):
        manifest = tmp_path / f"source_{index}.jsonl"
        manifest.write_text(json.dumps({"audio_path": str(wav), "text": f"source {index}"}) + "\n")
        source = {
            "dataset_name": "jsonl",
            "jsonl_paths": str(manifest),
            "add_task_info": {"style": "verb", "language": "English"},
            "post_process": {"verl_format": {"prompt_key": "prompt"}},
        }
        if index:
            source["post_process"]["audio_augment"] = {"aresample": 44100, "start": "10%", "end": "-10%"}
        sources.append(source)
    config = OmegaConf.create({"train_files": "train", "version": 2609, "train_data": sources})

    data = ASRDataset("train", None, config)

    for index, expected in enumerate([(16000, 16000), (35280, 44100)]):
        segment = data[index]["asr_segments"][0]
        assert isinstance(segment["audio_path"], dict)
        audio, rate = load_raw_audio(segment)
        assert (len(audio), rate) == expected


@pytest.mark.parametrize("time_range", [None, {"start": 0.125, "end": -0.125}, {"start": "25%", "end": "75%"}])
def test_dataset_block_loads_resampled_segments_without_rewriting_manifest(tmp_path, time_range):
    import numpy as np
    import soundfile as sf

    wav = tmp_path / "audio.wav"
    sf.write(wav, np.zeros(16000, dtype=np.float32), 16000)
    manifest = tmp_path / "data.jsonl"
    contents = json.dumps({"audio_path": [f"{wav}#0:0.5", f"{wav}#0.5:1"], "text": "test"}) + "\n"
    manifest.write_text(contents)
    source = {
        "dataset_name": "jsonl",
        "jsonl_paths": str(manifest),
        "add_task_info": {"style": "verb", "language": "English"},
        "post_process": {"audio_augment": {"aresample": 8000}, "verl_format": {"prompt_key": "prompt"}},
    }
    if time_range is not None:
        source["post_process"]["audio_augment"].update(time_range)
    config = OmegaConf.create({"train_files": "train", "version": 2609, "train_data": [source]})

    row = ASRDataset("train", None, config)[0]

    assert len(row["asr_segments"]) == 2
    for segment in row["asr_segments"]:
        audio, rate = load_raw_audio(segment)
        assert rate == 8000
        assert len(audio) == (4000 if time_range is None else 2000)
        if time_range is not None:
            assert {key: segment["audio_path"][key] for key in ("start", "end")} == time_range
    assert manifest.read_text() == contents


def test_scalar_and_range_settings_align_across_training_sources(tmp_path):
    import numpy as np
    import soundfile as sf

    wav = tmp_path / "audio.wav"
    sf.write(wav, np.zeros(16000), 16000)
    sources = []
    for index, settings in enumerate(
        [
            {"aresample": 8000, "volume": 1, "equalizer": {"f": 500, "g": -3}},
            {"aresample": [8000, 16000], "volume": [0.5, 0.9], "equalizer": {"f": [500.5, 1000.5], "g": [-6.0, 0.0]}},
        ]
    ):
        manifest = tmp_path / f"source_{index}.jsonl"
        manifest.write_text(json.dumps({"audio_path": str(wav), "text": "test"}) + "\n")
        sources.append(
            {
                "dataset_name": "jsonl",
                "jsonl_paths": str(manifest),
                "add_task_info": {"style": "verb", "language": "English"},
                "post_process": {"audio_augment": settings, "verl_format": {"prompt_key": "prompt"}},
            }
        )
    data = ASRDataset("train", None, OmegaConf.create({"train_files": "train", "version": 2609, "train_data": sources}))
    for index in range(2):
        segment = data[index]["asr_segments"][0]
        spec = segment["audio_path"]
        assert isinstance(spec["aresample"], int)
        assert isinstance(spec["equalizer"]["g"], float)
        audio, rate = load_raw_audio(segment)
        assert 8000 <= rate <= 16000
        assert len(audio) == rate
