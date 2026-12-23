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
"""Measured-RIR timing, deterministic selection, codec/noise order and packaging."""

import importlib.util
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from datasets import Dataset
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from recipe.phimm.data.dataset import process_ds
from recipe.phimm.utils.audio import get_audio_duration, load_raw_audio
from recipe.phimm.utils.audio_reverb import resolve_reverb_settings, reverberate

from verl.audio_source import parse_audio_spec
from verl.audio_zip import read_zip_audio


def write_wave(path, samples, rate=16000):
    sf.write(path, samples, rate, subtype="FLOAT")
    return str(path)


@pytest.fixture
def sources(tmp_path):
    rate = 16000
    audio = np.zeros(rate)
    audio[1600:8000] = 0.3 * np.sin(2 * np.pi * 437 * np.arange(6400) / rate)
    speech = write_wave(tmp_path / "speech.wav", audio)
    paths = []
    for i, decay in enumerate([0.3, 0.6, 0.8]):
        rir = np.zeros(4000)
        rir[160] = 1
        rir[800] = decay
        rir[1600] = decay**2
        paths.append(write_wave(tmp_path / f"rir_{i}.wav", rir))
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("".join(json.dumps({"audio_path": p}) + "\n" for p in paths))
    return speech, paths, str(manifest)


@pytest.mark.parametrize("wet", [0, 0.5, 1])
def test_convolution_matches_reference_and_preserves_alignment(sources, wet):
    speech, paths, _ = sources
    dry, rate = sf.read(speech)
    rir, _ = sf.read(paths[0])
    expected = np.convolve(dry, rir)[160 : 160 + len(dry)]
    expected *= np.sqrt(np.mean(dry**2) / np.mean(expected**2))
    actual, sr = load_raw_audio({"audio_path": {"audio_path": speech, "reverb": {"rir_path": paths[0], "wet": wet}}})
    assert sr == rate and actual.shape == dry.shape
    np.testing.assert_allclose(actual, (1 - wet) * dry + wet * expected, atol=1e-12)
    assert np.argmax(np.abs(actual) > 0.05) == np.argmax(np.abs(dry) > 0.05)
    if wet:
        assert np.any(np.abs(actual[8000:10000]) > 0.01)


def test_resample_rir_and_stereo_channels_independently(tmp_path):
    rir = np.zeros(800)
    rir[80] = 1
    path = write_wave(tmp_path / "8k_rir.wav", rir, 8000)
    data = np.random.default_rng(4).normal(size=(4410, 2))
    actual = reverberate(data, 44100, {"rir_path": path})
    assert actual.shape == data.shape and np.isfinite(actual).all()
    for channel in range(2):
        expected = reverberate(data[:, channel], 44100, {"rir_path": path})
        np.testing.assert_allclose(actual[:, channel], expected, atol=1e-12)


def test_dry_skips_rir_io_and_duration_preview_never_needs_rir(sources):
    speech, _, _ = sources
    dry, rate = load_raw_audio({"audio_path": speech})
    actual, sr = load_raw_audio({"audio_path": {"audio_path": speech, "reverb": {"rir_path": "missing.wav", "wet": 0}}})
    np.testing.assert_array_equal(actual, dry)
    assert sr == rate
    assert get_audio_duration(
        {"audio_path": speech, "atempo": [0.8, 1.2], "reverb": {"rir_path": "missing.wav"}}
    ) == get_audio_duration({"audio_path": speech, "atempo": [0.8, 1.2]})


@pytest.mark.parametrize(
    "settings",
    [
        None,
        {},
        {"wet": 1},
        {"rir_path": []},
        {"rir_path": [1]},
        {"manifest": []},
        {"rir_path": "x", "manifest": "y"},
        {"rir_path": "x", "wet": [-1, 1]},
        {"rir_path": "x", "wet": True},
        {"rir_path": "x", "unknown": None},
    ],
)
def test_invalid_settings_fail_before_audio_io(settings):
    if settings is None:
        # Arrow-inserted top-level nulls are absent, matching other effects.
        assert parse_audio_spec({"audio_path": "x", "reverb": None}) == {"audio_path": "x"}
        return
    with pytest.raises(ValueError):
        process_ds(Dataset.from_dict({"audio_path": []}), audio_augment={"reverb": settings})


@pytest.mark.parametrize("kind", ["silent", "nonfinite", "stereo"])
def test_invalid_rir_waveform_fails(sources, tmp_path, kind):
    speech, _, _ = sources
    rir = np.zeros(100) if kind == "silent" else np.full(100, np.nan) if kind == "nonfinite" else np.ones((100, 2))
    path = write_wave(tmp_path / "invalid.wav", rir)
    with pytest.raises(ValueError, match="RIR"):
        load_raw_audio({"audio_path": {"audio_path": speech, "reverb": {"rir_path": path}}})


@pytest.mark.parametrize("rows", [[], [None], [{"audio_path": "x"}, {"audio_path": "x"}]])
def test_invalid_manifest_fails_before_sampling(tmp_path, rows):
    manifest = tmp_path / "invalid.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        resolve_reverb_settings({"reverb": {"manifest": str(manifest)}})


def test_hard_v2_composition_sampling_arrow_and_measured_noise(sources, monkeypatch):
    speech, paths, manifest = sources
    directory = Path(__file__).resolve().parents[1] / "src/recipe/phimm/config/v2611_dev/earnings/prompt_ctx/fisher"
    OmegaConf.register_new_resolver("eval", lambda text: eval(text, {"__builtins__": {}}, {}), replace=True)
    with initialize_config_dir(config_dir=str(directory), version_base=None):
        config = compose(config_name="remax_fisher_sc23_v0_sr441_hard_v2")
        base = compose(config_name="remax_fisher_sc23_v0_sr441_hard")
    base.trainer.experiment_name = config.trainer.experiment_name
    for key in ["actor_rollout_ref", "reward_map", "rewards", "asr", "trainer"]:
        assert OmegaConf.to_container(config[key], resolve=True) == OmegaConf.to_container(base[key], resolve=True)
    assert config.data.val_data == base.data.val_data
    settings = OmegaConf.to_container(config.data.train_data[0].post_process.audio_augment, resolve=True)
    assert settings.pop("reverb") == {
        "manifest": "az://orngwus2cresco/data/boren/data/augmentation/but_reverbdb_19_06_v1/manifest.jsonl",
        "wet": [0.5, 1.0],
    }
    assert settings == OmegaConf.to_container(base.data.train_data[0].post_process.audio_augment, resolve=True)
    settings["reverb"] = {"manifest": manifest, "wet": [0.5, 1.0]}
    ds = Dataset.from_list([{"audio_path": [speech, speech]} for _ in range(10)])
    prepared = process_ds(ds, audio_augment=settings)
    assert prepared.to_list() == process_ds(ds, audio_augment={**settings, "num_proc": 2}).to_list()
    specs = [spec for row in prepared for spec in row["audio_path"]]
    assert {spec["reverb"]["rir_path"] for spec in specs} == set(paths)
    assert all(0.5 <= spec["reverb"]["wet"] <= 1 for spec in specs)
    assert all("manifest" not in spec["reverb"] for spec in specs)
    plain = process_ds(ds, audio_augment={"aresample": 44100})
    # Arrow fills absent nested fields with nulls when building a mixed schema.
    mixed = Dataset.from_list(prepared.to_list() + plain.to_list())
    parse_audio_spec(mixed[-1]["audio_path"][0])

    def forbid_sampling(*args, **kwargs):
        raise AssertionError("Prepared RIR and scalar settings must not be sampled again")

    monkeypatch.setattr(np.random, "uniform", forbid_sampling)
    # randint remains available solely for fresh noise realization seeds.
    spec = specs[0]
    coded, sr = load_raw_audio({"audio_path": {k: v for k, v in spec.items() if k != "snr"}})
    first, rate = load_raw_audio({"audio_path": spec})
    second, _ = load_raw_audio({"audio_path": spec})
    assert rate == sr == 44100 and first.shape == coded.shape
    for noisy in [first, second]:
        assert np.isfinite(noisy).all()
        measured = 10 * np.log10(np.mean(coded**2) / np.mean((noisy - coded) ** 2))
        assert measured == pytest.approx(spec["snr"], abs=1e-4)
    assert not np.array_equal(first, second)


def test_prepare_bundle_preserves_real_bytes_and_excludes_noise(sources, tmp_path):
    _, paths, _ = sources
    module_path = Path(__file__).resolve().parents[1] / "scripts/prepare_but_reverbdb.py"
    spec = importlib.util.spec_from_file_location("prepare_rir", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    archive = tmp_path / "source.tgz"
    with tarfile.open(archive, "w:gz") as target:
        for i, path in enumerate(paths):
            target.add(path, arcname=f"room{i}/MicID01/SpkID01/01/RIR/rir.wav")
        target.add(paths[0], arcname="room0/MicID01/SpkID01/01/silence/noise.wav")
    output = tmp_path / "prepared"
    result = module.prepare(archive, output)
    rows = [json.loads(line) for line in (output / "manifest.jsonl").read_text().splitlines()]
    assert result["rir_count"] == 3 and result["rooms"] == ["room0", "room1", "room2"]
    for row, original in zip(rows, paths, strict=True):
        assert read_zip_audio(row["audio_path"]) == Path(original).read_bytes()
        audio, rate = sf.read(io.BytesIO(read_zip_audio(row["audio_path"])))
        assert rate == 16000 and audio.size == 4000
    assert result["archive_sha256"] and result["manifest_sha256"]
