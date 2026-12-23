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
"""Noise augmentation preserves source handling and achieves the requested SNR."""

import json

import numpy as np
import pytest
import soundfile as sf
from datasets import Dataset
from omegaconf import OmegaConf

from recipe.phimm.data.dataset import process_ds
from recipe.phimm.tools.random_segment import random_segment
from recipe.phimm.utils.audio import get_audio_duration, load_audio, load_raw_audio
from verl import audio_cache


@pytest.fixture
def source(tmp_path):
    rate = 16000
    time = np.arange(2 * rate) / rate
    waveform = (0.1 + 0.3 * time) * np.sin(2 * np.pi * 500 * time)
    path = tmp_path / "speech.wav"
    sf.write(path, waveform, rate, subtype="FLOAT")
    return str(path)


def measured_snr(clean, noisy):
    return 10 * np.log10(np.mean(clean.astype(np.float64) ** 2) / np.mean((noisy - clean).astype(np.float64) ** 2))


@pytest.mark.parametrize("snr", [-10, 0, 10, 30])
@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("rate", [8000, 44100])
@pytest.mark.parametrize("json_encoded", [False, True])
def test_noise_snr_after_selection_and_resampling(source, snr, rate, json_encoded, scalar):
    settings = {"audio_path": source + "#0.25:1.75", "start": "10%", "end": "90%", "aresample": rate}
    clean, clean_rate = load_raw_audio({"audio_path": settings})
    spec = {**settings, "snr": snr if scalar else [snr, snr]}
    reference = json.dumps(spec) if json_encoded else spec

    noisy, noisy_rate = load_raw_audio({"audio_path": reference})

    assert noisy_rate == clean_rate == rate
    assert noisy.shape == clean.shape
    assert noisy.dtype == clean.dtype
    assert np.isfinite(noisy).all()
    assert measured_snr(clean, noisy) == pytest.approx(snr, abs=1e-4)
    assert get_audio_duration(reference) == pytest.approx(get_audio_duration(settings))


def test_noise_is_redrawn_on_each_load_and_model_rate_is_preserved(source):
    spec = {"audio_path": source, "aresample": 44100, "snr": [10, 10]}
    first, _ = load_raw_audio({"audio_path": spec})
    second, _ = load_raw_audio({"audio_path": spec})
    model_audio, model_rate = load_audio({"audio_path": spec})
    assert not np.array_equal(first, second)
    assert model_rate == 16000
    assert len(model_audio) == 32000
    assert np.isfinite(model_audio).all()


def test_silence_stays_silent(tmp_path):
    path = tmp_path / "silence.wav"
    sf.write(path, np.zeros(16000), 16000)
    noisy, rate = load_raw_audio({"audio_path": {"audio_path": str(path), "snr": [0, 0]}})
    assert rate == 16000
    np.testing.assert_array_equal(noisy, np.zeros(16000))


@pytest.mark.parametrize(
    "snr",
    [
        True,
        float("nan"),
        float("inf"),
        "10",
        None,
        [],
        [0],
        [0, 1, 2],
        [12, 0],
        [True, 12],
        [0, "12"],
        [float("nan"), 12],
        [0, float("inf")],
        [-float("inf"), 12],
    ],
)
def test_invalid_snr_fails_before_io_and_on_empty_dataset(snr):
    with pytest.raises(ValueError, match="snr"):
        load_raw_audio({"audio_path": json.dumps({"audio_path": "missing.wav", "snr": snr})})
    with pytest.raises(ValueError, match="snr"):
        process_ds(Dataset.from_dict({"audio_path": []}), audio_augment={"snr": snr})


def test_block_assigns_noise_and_allows_overrides(source):
    data = Dataset.from_list([{"audio_path": [source, json.dumps({"audio_path": source, "snr": [30, 30]})]}])
    settings = OmegaConf.create({"snr": [10, 10], "aresample": 44100})
    processed = process_ds(data, audio_augment=settings)
    clean, _ = load_raw_audio({"audio_path": {"audio_path": source, "aresample": 44100}})
    for spec in processed[0]["audio_path"]:
        assert spec["snr"] == 10
        noisy, _ = load_raw_audio({"audio_path": spec})
        assert measured_snr(clean, noisy) == pytest.approx(10, abs=1e-4)
    assert data[0]["audio_path"][0] == source


def test_noise_settings_survive_segmentation(source):
    spec = {"audio_path": source, "snr": [10, 10], "start": "25%", "end": "75%"}
    data = Dataset.from_list([{"audio_path": json.dumps(spec)}])
    segments = random_segment(data, segment_count=[2, 2], even_split=True)[0]["audio_path"]
    assert len(segments) == 2
    for reference in segments:
        settings = json.loads(reference)
        assert settings.pop("snr") == [10, 10]
        clean, _ = load_raw_audio({"audio_path": settings})
        noisy, _ = load_raw_audio({"audio_path": reference})
        assert len(clean) == 8000
        assert measured_snr(clean, noisy) == pytest.approx(10, abs=1e-4)


def test_cache_preserves_noise_settings_and_deduplicates_files(tmp_path, monkeypatch):
    monkeypatch.setattr(audio_cache, "LOCAL_DATA_ROOT", tmp_path)
    remote = audio_cache.ORANGE_DATA_PREFIX + "test/archive.audio"
    first = {"audio_path": remote + "!17:100#0:1", "snr": [10, 10]}
    second = {**first, "snr": [30, 30]}
    assert audio_cache._cache_sources([first, second]) == (remote,)
    for spec in (first, second):
        cached = audio_cache.local_audio_source(json.dumps(spec))
        assert json.loads(cached) == {**spec, "audio_path": str(tmp_path / "test/archive.audio") + "!17:100#0:1"}


def test_arrow_null_noise_setting_is_unset(source):
    plain = {"audio_path": source}
    clean, rate = load_raw_audio({"audio_path": plain})
    actual, actual_rate = load_raw_audio({"audio_path": {**plain, "snr": None}})
    assert actual_rate == rate
    np.testing.assert_array_equal(actual, clean)


@pytest.mark.parametrize("json_encoded", [False, True])
def test_snr_is_sampled_uniformly_per_utterance_load(source, json_encoded):
    settings = {"audio_path": source, "start": 0, "end": 0.1}
    clean, _ = load_raw_audio({"audio_path": settings})
    noisy_settings = {**settings, "snr": [0, 12]}
    reference = json.dumps(noisy_settings) if json_encoded else noisy_settings
    state = np.random.get_state()
    try:
        np.random.seed(123)
        observed = []
        for _ in range(256):
            noisy, _ = load_raw_audio({"audio_path": reference})
            observed.append(measured_snr(clean, noisy))
    finally:
        np.random.set_state(state)
    observed = np.asarray(observed)
    assert np.all((observed >= 0) & (observed <= 12))
    assert np.std(observed) > 2.5
    assert np.mean(observed) == pytest.approx(6, abs=1)
    counts, _ = np.histogram(observed, bins=[0, 3, 6, 9, 12])
    assert np.all((counts >= 32) & (counts <= 96))
    assert not np.allclose(observed, np.round(observed))


def test_data_block_samples_snr_before_loading(source, monkeypatch):
    data = Dataset.from_list([{"audio_path": [source, source]}])
    processed = process_ds(data, audio_augment=OmegaConf.create({"snr": [0, 12]}))
    specs = processed[0]["audio_path"]
    assert all(isinstance(spec["snr"], float) and 0 <= spec["snr"] <= 12 for spec in specs)
    assert processed.to_list() == process_ds(processed, audio_augment={}).to_list()

    def forbid_sampling(*args, **kwargs):
        raise AssertionError("Loading sampled SNR must not draw a new target")

    monkeypatch.setattr(np.random, "uniform", forbid_sampling)
    clean, _ = load_raw_audio({"audio_path": source})
    measured = [measured_snr(clean, load_raw_audio({"audio_path": spec})[0]) for spec in specs]
    assert all(0 <= value <= 12 for value in measured)
    assert measured == pytest.approx([spec["snr"] for spec in specs], abs=1e-4)
    assert abs(measured[0] - measured[1]) > 1e-5
    first, _ = load_raw_audio({"audio_path": specs[0]})
    second, _ = load_raw_audio({"audio_path": specs[0]})
    assert not np.array_equal(first, second)
    assert measured_snr(clean, first) == pytest.approx(specs[0]["snr"], abs=1e-4)
    assert measured_snr(clean, second) == pytest.approx(specs[0]["snr"], abs=1e-4)


def test_old_scalar_snr_field_is_rejected():
    with pytest.raises(ValueError, match="snr_db"):
        load_raw_audio({"audio_path": {"audio_path": "missing.wav", "snr_db": 10}})
    with pytest.raises(ValueError, match="snr_db"):
        process_ds(Dataset.from_dict({"audio_path": []}), audio_augment={"snr_db": 10})
