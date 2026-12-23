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
"""JSON time ranges share the existing source-selection and duration semantics."""

import io
import json

import numpy as np
import pytest
import soundfile as sf
from datasets import Dataset
from recipe.phimm.data.dataset import process_ds
from recipe.phimm.utils.audio import get_audio_duration, load_raw_audio

from verl import audio_cache


@pytest.fixture
def source(tmp_path):
    wave = np.linspace(-0.75, 0.75, 32000, dtype=np.float32)
    path = tmp_path / "audio.wav"
    sf.write(path, wave, 16000, subtype="FLOAT")
    return str(path), wave


@pytest.mark.parametrize(
    "time_range, start, end",
    [
        ([0.25, 1.25], 4000, 20000),
        (["25%", "75%"], 8000, 24000),
        ([None, 0.5], 0, 8000),
        ([0.5, None], 8000, 32000),
        ([None, None], 0, 32000),
        (["50%", None], 16000, 32000),
        ([None, "50%"], 0, 16000),
        ([0.25, -0.25], 4000, 28000),
        (["25%", "-25%"], 8000, 24000),
    ],
)
def test_json_time_range_matches_waveform_slice_and_duration(source, time_range, start, end):
    path, wave = source
    spec = json.dumps({"audio_path": path, **dict(zip(("start", "end"), time_range, strict=True))})

    actual, rate = load_raw_audio({"audio_path": spec})

    assert rate == 16000
    np.testing.assert_array_equal(actual, wave[start:end])
    assert get_audio_duration(spec) == pytest.approx((end - start) / rate)


@pytest.mark.parametrize(
    "time_range, start, end",
    [
        ({"start": 0, "end": 10}, 0, 160000),
        ({"start": "10%", "end": "90%"}, 32000, 288000),
        ({"start": 0, "end": -1}, 0, 304000),
        ({"start": "10%", "end": "-10%"}, 32000, 288000),
        ({"start": 10}, 160000, 320000),
        ({"end": 10}, 0, 160000),
        ({"start": None, "end": None}, 0, 320000),
        ({}, 0, 320000),
    ],
)
def test_object_time_range_matches_waveform_and_duration(tmp_path, time_range, start, end):
    wave = np.linspace(-0.75, 0.75, 320000, dtype=np.float32)
    path = tmp_path / "twenty_seconds.wav"
    sf.write(path, wave, 16000, subtype="FLOAT")
    spec = json.dumps({"audio_path": str(path), **time_range})

    actual, rate = load_raw_audio({"audio_path": spec})

    assert rate == 16000
    np.testing.assert_array_equal(actual, wave[start:end])
    assert get_audio_duration(spec) == pytest.approx((end - start) / rate)


@pytest.mark.parametrize("time_range", [{"start": 0, "end": 1}, [0, 1], None])
def test_nested_ranges_are_rejected(time_range):
    spec = {"audio_path": "missing.wav", "time_range": time_range}
    for reference in (spec, json.dumps(spec)):
        with pytest.raises(ValueError, match="time_range"):
            load_raw_audio({"audio_path": reference})
    with pytest.raises(ValueError, match="time_range"):
        process_ds(Dataset.from_dict({"audio_path": []}), audio_augment={"time_range": time_range})


@pytest.mark.parametrize("kind", ["audio", "zip"])
def test_json_range_on_archive_with_nested_path_selectors(source, tmp_path, kind):
    _, wave = source
    encoded = io.BytesIO()
    sf.write(encoded, wave, 16000, format="WAV", subtype="FLOAT")
    payload = encoded.getvalue()
    archive = tmp_path / f"archive.{kind}"
    archive.write_bytes(b"prefix" + payload + b"suffix")
    # Original 2s -> inner 1.5s -> inner 1s -> JSON 0.5s.
    path = f"{archive}!6:{len(payload)}#0.25:1.75#0.25:1.25"
    spec = json.dumps({"audio_path": path, "start": "0%", "end": "50%"})

    actual, rate = load_raw_audio({"audio_path": spec})

    assert rate == 16000
    np.testing.assert_array_equal(actual, wave[8000:16000])
    assert get_audio_duration(spec) == pytest.approx(0.5)


@pytest.mark.parametrize("inner_ranges", [False, True])
def test_json_range_selects_across_concatenation_boundary(source, inner_ranges):
    path, wave = source
    paths = f"{path}#0:1;{path}#1:2" if inner_ranges else f"{path};{path}"
    time_range = {"start": 0.5, "end": 1.5} if inner_ranges else {"start": 1.5, "end": 2.5}
    spec = json.dumps({"audio_path": paths, **time_range})

    actual, rate = load_raw_audio({"audio_path": spec})

    expected = wave[8000:24000] if inner_ranges else np.concatenate([wave[24000:], wave[:8000]])
    np.testing.assert_array_equal(actual, expected)
    assert rate == 16000
    assert get_audio_duration(spec) == pytest.approx(1)


def test_dataset_block_assigns_range_and_resampling_to_each_segment(source):
    path, _ = source
    ds = Dataset.from_list([{"audio_path": [path, path + "#0.5:1.5"]}])
    result = process_ds(ds, audio_augment={"aresample": 44100, "start": 0.25, "end": 0.75})

    for spec in result[0]["audio_path"]:
        assert {key: spec[key] for key in ("start", "end")} == {"start": 0.25, "end": 0.75}
        audio, rate = load_raw_audio({"audio_path": spec})
        assert (len(audio), rate) == (22050, 44100)
        assert get_audio_duration(spec) == pytest.approx(0.5)


def test_cache_preserves_json_range_and_deduplicates_nested_selectors(tmp_path, monkeypatch):
    monkeypatch.setattr(audio_cache, "LOCAL_DATA_ROOT", tmp_path)
    remote = audio_cache.ORANGE_DATA_PREFIX + "test/archive.zip"
    calls = []

    def transfer(source, destination):
        calls.append(source)
        destination.write_bytes(b"archive")

    monkeypatch.setattr(audio_cache, "_run_bbb_transfer", transfer)
    path = remote + "!10:20#0:2"
    spec = {"audio_path": path, "start": 0.25, "end": 1.25, "aresample": 44100}
    source = json.dumps(spec)

    cached = audio_cache.localize_audio_source(source)

    local_spec = json.loads(cached)
    assert local_spec == {**spec, "audio_path": str(tmp_path / "test/archive.zip") + "!10:20#0:2"}
    assert audio_cache._cache_sources([source, path]) == (remote,)
    assert calls == [remote]


def test_cache_supports_structured_segment_lists(tmp_path, monkeypatch):
    monkeypatch.setattr(audio_cache, "LOCAL_DATA_ROOT", tmp_path)
    remote = audio_cache.ORANGE_DATA_PREFIX + "test/archive.audio"
    source = {"audio_path": remote + "!10:20#0:2", "aresample": 44100, "start": "10%", "end": "-10%"}
    calls = []

    def transfer(path, destination):
        calls.append(path)
        destination.write_bytes(b"archive")

    monkeypatch.setattr(audio_cache, "_run_bbb_transfer", transfer)
    assert audio_cache._cache_sources([[source, source]]) == (remote,)
    cached = audio_cache.localize_audio_source(source)
    assert cached == {**source, "audio_path": str(tmp_path / "test/archive.audio") + "!10:20#0:2"}
    assert audio_cache.resolve_audio_source(source) == cached
    assert calls == [remote]


@pytest.mark.parametrize(
    "settings",
    [
        {"start": True, "end": 1},
        {"start": "0", "end": "1"},
        {"start": 0, "end": "50%"},
        {"start": "0%", "end": 1},
        {"start": float("nan"), "end": 1},
        {"start": 0, "end": float("inf")},
        {"start": -1, "end": 1},
        {"start": 1, "end": 1},
        {"start": 2, "end": 1},
        {"start": "0%", "end": "101%"},
        {"start": "100%"},
        {"start": "bad%", "end": "75%"},
        {"start": {}, "end": 1},
        {"start": "10%", "end": -1},
    ],
)
def test_invalid_json_range_fails_before_io_and_on_empty_dataset(settings):
    source = json.dumps({"audio_path": "missing.wav", **settings})
    with pytest.raises(ValueError, match="range"):
        load_raw_audio({"audio_path": source})
    with pytest.raises(ValueError, match="range"):
        process_ds(Dataset.from_dict({"audio_path": []}), audio_augment=settings)


@pytest.mark.parametrize("time_range", [{"start": 0, "end": 3}, {"start": 3}])
def test_json_range_outside_source_duration_is_rejected(source, time_range):
    path, _ = source
    spec = json.dumps({"audio_path": path, **time_range})
    with pytest.raises(ValueError, match="Invalid audio range"):
        load_raw_audio({"audio_path": spec})
    with pytest.raises(ValueError, match="Invalid audio range"):
        get_audio_duration(spec)
