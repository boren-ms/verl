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
"""JSON audio references apply resampling while retaining existing source syntax."""

import io
import json

import numpy as np
import pytest
import soundfile as sf
from recipe.phimm.utils.audio import get_audio_duration, load_audio, load_raw_audio

from verl import audio_cache


@pytest.fixture
def tone(tmp_path):
    rate = 16000
    waveform = np.sin(2 * np.pi * 1000 * np.arange(rate) / rate).astype(np.float32)
    path = tmp_path / "tone.wav"
    sf.write(path, waveform, rate, subtype="FLOAT")
    return str(path), waveform


@pytest.mark.parametrize("rate", [8000, 16000, 44100, 441000])
def test_json_resampling_preserves_duration_and_pitch(tone, rate):
    path, _ = tone
    source = json.dumps({"audio_path": path, "aresample": rate})

    wave, actual_rate = load_raw_audio({"audio_path": source})

    assert actual_rate == rate
    assert len(wave) == rate
    peak_hz = np.argmax(np.abs(np.fft.rfft(wave))) * rate / len(wave)
    assert peak_hz == pytest.approx(1000)
    assert get_audio_duration(source) == pytest.approx(1)
    model_wave, model_rate = load_audio({"audio_path": source})
    assert model_rate == 16000
    assert len(model_wave) == 16000


def test_downsampling_augmentation_changes_model_waveform(tmp_path):
    wave = np.sin(2 * np.pi * 6000 * np.arange(16000) / 16000).astype(np.float32)
    path = tmp_path / "high_frequency.wav"
    sf.write(path, wave, 16000, subtype="FLOAT")
    source = json.dumps({"audio_path": str(path), "aresample": 8000})

    augmented, rate = load_audio({"audio_path": source})

    assert rate == 16000
    assert len(augmented) == len(wave)
    assert np.mean(augmented**2) < np.mean(wave**2) * 0.01


def test_json_without_augmentation_matches_plain_path(tone):
    path, expected = tone
    actual, rate = load_raw_audio({"audio_path": json.dumps({"audio_path": path})})
    assert rate == 16000
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("kind", ["file", "audio", "zip", "legacy_chunk"])
def test_json_resampling_supports_existing_references(tone, tmp_path, kind):
    path, wave = tone
    if kind != "file":
        encoded = io.BytesIO()
        sf.write(encoded, wave, 16000, format="WAV", subtype="FLOAT")
        payload = encoded.getvalue()
        archive = tmp_path / f"archive.{kind if kind != 'legacy_chunk' else 'audio'}"
        if kind == "legacy_chunk":
            archive.write_bytes(b"audio" + (0).to_bytes(4, "little") * 2 + len(payload).to_bytes(4, "little") + payload)
            path = f"{archive}:1:0"
        else:
            archive.write_bytes(b"prefix" + payload + b"suffix")
            path = f"{archive}!6:{len(payload)}"
    source = json.dumps({"audio_path": path + "#0.25:0.75#0%:50%", "aresample": 8000})

    actual, rate = load_raw_audio({"audio_path": source})

    assert rate == 8000
    assert len(actual) == 2000
    assert get_audio_duration(source) == pytest.approx(0.25)


def test_json_concatenation_resamples_complete_source(tone):
    path, _ = tone
    source = json.dumps({"audio_path": f"{path}#0:0.25;{path}#0.5:0.75", "aresample": 8000})

    actual, rate = load_raw_audio({"audio_path": source})

    assert rate == 8000
    assert len(actual) == 4000
    assert get_audio_duration(source) == pytest.approx(0.5)


@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("concatenated", [False, True])
def test_json_segment_list_passes_through_dataset_and_offline_segmentation(tone, tmp_path, selected, concatenated):
    from datasets import Dataset
    from omegaconf import OmegaConf
    from recipe.phimm.agentic.dataset import ASRDataset
    from recipe.phimm.tools.random_segment import random_segment

    path, _ = tone
    spec = {"audio_path": f"{path};{path}" if concatenated else path, "aresample": 8000}
    if selected:
        spec.update(start="25%", end="75%")
    source = json.dumps(spec)
    segmented = random_segment(Dataset.from_list([{"audio_path": source}]), segment_count=[2, 2], even_split=True)
    paths = segmented[0]["audio_path"]
    manifest = tmp_path / "data.jsonl"
    manifest.write_text(json.dumps({"audio_path": paths, "text": "test"}) + "\n")
    config = OmegaConf.create(
        {
            "train_files": "train",
            "version": 2609,
            "train_data": [
                {
                    "dataset_name": "jsonl",
                    "jsonl_paths": str(manifest),
                    "add_task_info": {"style": "verb", "language": "English", "lang_hint": True},
                    "post_process": {"verl_format": {"prompt_key": "prompt"}},
                }
            ],
        }
    )

    row = ASRDataset("train", None, config)[0]

    assert [segment["audio_path"] for segment in row["asr_segments"]] == paths
    for segment in row["asr_segments"]:
        actual, rate = load_raw_audio(segment)
        assert rate == 8000
        assert len(actual) == (2000 if selected else 4000) * (2 if concatenated else 1)


@pytest.mark.parametrize(
    "spec, message",
    [
        ({"audio_path": "missing.wav", "aresample": rate}, "finite integers")
        for rate in [0, -16000, True, 44100.5, "44100", None]
    ]
    + [
        ({"aresample": 44100}, "non-empty audio_path"),
        ({"audio_path": []}, "non-empty audio_path"),
        ({"audio_path": " "}, "non-empty audio_path"),
        ({"audio_path": "missing.wav", "noise": True}, "Unsupported audio augmentation"),
    ],
)
def test_invalid_augmentation_fails_before_audio_io(spec, message):
    with pytest.raises(ValueError, match=message):
        load_raw_audio({"audio_path": json.dumps(spec)})


def test_malformed_json_is_explicit_error():
    with pytest.raises(ValueError, match="Invalid JSON audio reference"):
        load_raw_audio({"audio_path": '{"audio_path":'})


def test_json_cache_preserves_augmentation_and_deduplicates_physical_file(tmp_path, monkeypatch):
    monkeypatch.setattr(audio_cache, "LOCAL_DATA_ROOT", tmp_path)
    remote = audio_cache.ORANGE_DATA_PREFIX + "test/archive.zip"
    calls = []

    def transfer(source, destination):
        calls.append(source)
        destination.write_bytes(b"encoded archive")

    monkeypatch.setattr(audio_cache, "_run_bbb_transfer", transfer)
    for rate in [8000, 44100]:
        source = json.dumps({"audio_path": remote + "!10:20#0:1", "aresample": rate})
        cached = audio_cache.localize_audio_source(source)
        assert json.loads(cached) == {
            "audio_path": str(tmp_path / "test/archive.zip") + "!10:20#0:1",
            "aresample": rate,
        }
        assert audio_cache.resolve_audio_source(source) == cached
    assert calls == [remote]
    merged = json.dumps({"audio_path": remote + "!10:20;" + remote + "!30:40", "aresample": 8000})
    assert audio_cache._cache_sources([merged]) == (remote,)


@pytest.mark.parametrize("json_encoded", [False, True])
@pytest.mark.parametrize("segment_list", [False, True])
@pytest.mark.parametrize("kind", ["file", "audio", "zip", "legacy_chunk", "concatenated", "time_range"])
def test_plain_or_json_string_in_jsonl_manifest(tone, tmp_path, json_encoded, segment_list, kind):
    from omegaconf import OmegaConf
    from recipe.phimm.agentic.dataset import ASRDataset

    path, wave = tone
    if kind in {"audio", "zip", "legacy_chunk"}:
        encoded = io.BytesIO()
        sf.write(encoded, wave, 16000, format="WAV", subtype="FLOAT")
        payload = encoded.getvalue()
        archive = tmp_path / f"archive.{kind if kind != 'legacy_chunk' else 'audio'}"
        if kind == "legacy_chunk":
            archive.write_bytes(b"audio" + (0).to_bytes(4, "little") * 2 + len(payload).to_bytes(4, "little") + payload)
            path = f"{archive}:1:0"
        else:
            archive.write_bytes(b"prefix" + payload)
            path = f"{archive}!6:{len(payload)}"
    elif kind == "concatenated":
        path = f"{path}#0:0.5;{path}#0.5:1"
    elif kind == "time_range":
        path += "#0:1#0%:100%"
    reference = (
        json.dumps({"audio_path": path, "aresample": 8000, "start": "10%", "end": "-10%"}) if json_encoded else path
    )
    manifest = tmp_path / "audio.jsonl"
    manifest.write_text(json.dumps({"audio_path": [reference] if segment_list else reference, "text": "test"}) + "\n")
    config = OmegaConf.create(
        {
            "train_files": "train",
            "version": 2609,
            "train_data": [
                {
                    "dataset_name": "jsonl",
                    "jsonl_paths": str(manifest),
                    "add_task_info": {"style": "verb", "language": "English"},
                    "post_process": {"verl_format": {"prompt_key": "prompt"}},
                }
            ],
        }
    )

    segments = ASRDataset("train", None, config)[0]["asr_segments"]

    assert len(segments) == 1
    assert segments[0]["audio_path"] == reference
    loaded, rate = load_raw_audio(segments[0])
    assert rate == (8000 if json_encoded else 16000)
    assert len(loaded) == (6400 if json_encoded else 16000)
    if not json_encoded:
        np.testing.assert_array_equal(loaded, wave)


@pytest.mark.parametrize("suffix", ["#0:5", "#0%:50%", " garbage", '\n{"audio_path":"other.wav"}'])
def test_trailing_content_outside_json_is_rejected(suffix):
    from datasets import Dataset
    from recipe.phimm.data.dataset import process_ds

    from verl.audio_source import parse_audio_spec

    source = json.dumps({"audio_path": "missing.wav"}) + suffix
    for operation in (
        lambda: parse_audio_spec(source),
        lambda: load_raw_audio({"audio_path": source}),
        lambda: get_audio_duration(source),
        lambda: audio_cache.local_audio_source(source),
        lambda: process_ds(Dataset.from_list([{"audio_path": source}]), audio_augment={"aresample": 44100}),
    ):
        with pytest.raises(ValueError, match="place time selectors inside audio_path"):
            operation()
