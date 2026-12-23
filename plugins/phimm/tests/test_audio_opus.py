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
"""Lossy Opus augmentation and the composed SC23 hard-audio preset."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from datasets import Dataset
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from recipe.phimm.data.dataset import process_ds
from recipe.phimm.utils.audio import load_raw_audio


@pytest.mark.parametrize("rate,channels", [(16000, 1), (44100, 1), (44100, 2)])
def test_opus_is_lossy_and_preserves_rate_length_and_alignment(tmp_path, rate, channels):
    time = np.arange(rate + 137) / rate
    audio = 0.3 * np.sin(2 * np.pi * 437 * time)
    audio[: rate // 10] = 0
    if channels == 2:
        audio = np.column_stack((audio, audio * 0.6))
    path = tmp_path / "speech_like.wav"
    sf.write(path, audio, rate, subtype="FLOAT")
    clean, _ = load_raw_audio({"audio_path": str(path)})
    result, actual_rate = load_raw_audio({"audio_path": {"audio_path": str(path), "opus": {"bitrate": 8000}}})
    assert actual_rate == rate
    assert result.shape == clean.shape
    assert np.isfinite(result).all()
    assert np.sqrt(np.mean((result - clean) ** 2)) > 1e-4
    # Codec priming must not move the onset of the speech envelope.
    onset = np.flatnonzero(np.abs(result) > 0.05)[0]
    assert onset / rate == pytest.approx(0.1, abs=0.01)


def test_noise_snr_is_measured_after_opus(tmp_path):
    rate = 16000
    path = tmp_path / "tone.wav"
    sf.write(path, 0.3 * np.sin(2 * np.pi * 437 * np.arange(rate) / rate), rate, subtype="FLOAT")
    settings = {"audio_path": str(path), "opus": {"bitrate": 12000}}
    coded, _ = load_raw_audio({"audio_path": settings})
    noisy, _ = load_raw_audio({"audio_path": {**settings, "snr": 7}})
    measured = 10 * np.log10(np.mean(coded**2) / np.mean((noisy - coded) ** 2))
    assert measured == pytest.approx(7, abs=1e-4)


@pytest.mark.parametrize(
    "opus",
    [
        {},
        {"bitrate": 5999},
        {"bitrate": True},
        {"bitrate": 8000.5},
        {"bitrate": [16000, 8000]},
        {"bitrate": 12000, "codec": "anything"},
    ],
)
def test_invalid_opus_fails_before_io(opus):
    with pytest.raises(ValueError):
        process_ds(Dataset.from_dict({"audio_path": []}), audio_augment={"opus": opus})
    with pytest.raises(ValueError):
        load_raw_audio({"audio_path": {"audio_path": "missing.wav", "opus": opus}})


def test_hard_preset_composes_samples_once_and_loads(tmp_path, monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "src/recipe/phimm/config/v2611_dev/earnings/prompt_ctx/fisher"
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        config = compose(config_name="remax_fisher_sc23_v0_sr441_hard")
        base = compose(config_name="remax_fisher_sc23_v0")
    # The new preset changes only the training data transform and output identity.
    base.trainer.experiment_name = config.trainer.experiment_name
    candidate = OmegaConf.to_container(config, resolve=True)
    reference = OmegaConf.to_container(base, resolve=True)
    for key in ["actor_rollout_ref", "reward_map", "rewards", "asr"]:
        assert candidate[key] == reference[key]
    assert config.data.val_data == base.data.val_data
    assert config.trainer.total_training_steps == 2082
    assert config.asr.expected_training_rows == 266555
    source = OmegaConf.to_container(config.data.train_data[0], resolve=True)
    settings = source["post_process"]["audio_augment"]
    assert settings["snr"] == [-10, 0]
    rate = 16000
    path = tmp_path / "tone.wav"
    sf.write(path, 0.3 * np.sin(2 * np.pi * 500 * np.arange(2 * rate) / rate), rate, subtype="FLOAT")
    dataset = Dataset.from_list([{"audio_path": [str(path), str(path)], "text": "reference"} for _ in range(3)])
    first = process_ds(dataset, audio_augment=settings)
    assert first.to_list() == process_ds(dataset, audio_augment={**settings, "num_proc": 2}).to_list()
    specs = [s for row in first for s in row["audio_path"]]
    assert len({s["opus"]["bitrate"] for s in specs}) > 1
    for spec in specs:
        assert isinstance(spec["opus"]["bitrate"], int)
        assert 8000 <= spec["opus"]["bitrate"] <= 16000
        assert 200 <= spec["highpass"] <= 400 < spec["lowpass"] <= 3800
        assert -10 <= spec["snr"] <= 0

    def forbid_sampling(*args, **kwargs):
        raise AssertionError("Loading a prepared segment must reuse stored settings")

    monkeypatch.setattr(np.random, "uniform", forbid_sampling)
    spec = specs[0]
    result, actual_rate = load_raw_audio({"audio_path": spec})
    repeated, _ = load_raw_audio({"audio_path": spec})
    assert actual_rate == 44100
    assert np.isfinite(result).all()
    clean_spec = {key: value for key, value in spec.items() if key != "snr"}
    coded, _ = load_raw_audio({"audio_path": clean_spec})
    for noisy in (result, repeated):
        measured = 10 * np.log10(np.mean(coded**2) / np.mean((noisy - coded) ** 2))
        assert measured == pytest.approx(spec["snr"], abs=1e-4)
    assert not np.array_equal(result, repeated)
    assert len(result) / actual_rate == pytest.approx(2 / spec["atempo"] + spec["aecho"]["delays"] / 1000, abs=0.04)
