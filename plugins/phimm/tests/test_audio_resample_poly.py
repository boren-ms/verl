# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""resample_method="poly" must match scipy.signal.resample_poly (the MoE front end)."""

import numpy as np
import pytest
import scipy.signal
import soundfile as sf
import torch
import torchaudio.functional as audio_functional

from recipe.phimm.utils import audio as audio_utils
from recipe.phimm.utils.audio import load_audio, resample_audio


@pytest.mark.parametrize(("rate", "up", "down"), [(8000, 2, 1), (44100, 160, 441), (48000, 1, 3)])
def test_poly_matches_scipy_reference(rate, up, down):
    source = np.random.default_rng(0).normal(0, 0.1, rate // 2)
    expected = scipy.signal.resample_poly(source, up, down).astype(np.float32)

    actual, actual_rate = resample_audio(source, rate, method="poly")

    assert actual_rate == 16000
    assert actual.dtype == np.float32
    assert len(actual) == len(source) * up // down
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("method", ["poly", "torchaudio", None])
def test_target_rate_audio_is_unchanged(method):
    source = np.random.default_rng(1).normal(size=1600)

    actual, rate = resample_audio(source, 16000, method=method)

    assert rate == 16000
    assert actual is source


@pytest.mark.parametrize("rate", [8000, 44100])
def test_load_audio_poly_matches_scipy_reference(tmp_path, rate):
    path = tmp_path / "source.wav"
    sf.write(path, np.random.default_rng(2).normal(0, 0.1, rate // 3), rate, subtype="PCM_16")
    decoded, _ = sf.read(path)
    g = np.gcd(rate, 16000)
    expected = scipy.signal.resample_poly(decoded, 16000 // g, rate // g).astype(np.float32)

    actual, actual_rate = load_audio({"audio_path": str(path)}, resample_method="poly")

    assert actual_rate == 16000
    np.testing.assert_array_equal(actual, expected)


def test_default_is_poly(tmp_path):
    assert audio_utils.DEFAULT_RESAMPLE_METHOD == "poly"
    path = tmp_path / "source.wav"
    sf.write(path, np.random.default_rng(3).normal(0, 0.1, 4000), 8000, subtype="PCM_16")
    decoded, _ = sf.read(path)
    expected = scipy.signal.resample_poly(decoded, 2, 1).astype(np.float32)

    for kwargs in ({}, {"resample_method": None}, {"resample_method": "poly"}):
        actual, _ = load_audio({"audio_path": str(path)}, **kwargs)
        np.testing.assert_array_equal(actual, expected)


def test_torchaudio_still_selectable(tmp_path):
    path = tmp_path / "source.wav"
    sf.write(path, np.random.default_rng(4).normal(0, 0.1, 4000), 8000, subtype="PCM_16")
    decoded, _ = sf.read(path)
    expected = audio_functional.resample(torch.from_numpy(decoded), 8000, 16000).numpy()

    actual, _ = load_audio({"audio_path": str(path)}, resample_method="torchaudio")

    np.testing.assert_array_equal(actual, expected)


def test_poly_multichannel_keeps_torchaudio_layout():
    source = np.random.default_rng(5).normal(0, 0.1, (8000, 2))

    poly, _ = resample_audio(source, 8000, method="poly")
    legacy, _ = resample_audio(source, 8000, method="torchaudio")

    assert poly.shape == legacy.shape == (2, 16000)
    for channel in range(2):
        np.testing.assert_array_equal(
            poly[channel], scipy.signal.resample_poly(source[:, channel], 2, 1).astype(np.float32)
        )


def test_invalid_method_rejected():
    with pytest.raises(ValueError, match="resample_method"):
        resample_audio(np.zeros(800), 8000, method="sinc")


def test_mixed_rate_concatenation_uses_requested_method(tmp_path):
    low, high = tmp_path / "low.wav", tmp_path / "high.wav"
    sf.write(low, np.random.default_rng(6).normal(0, 0.1, 4000), 8000, subtype="PCM_16")
    sf.write(high, np.random.default_rng(7).normal(0, 0.1, 8000), 16000, subtype="PCM_16")
    a, _ = sf.read(low)
    b, _ = sf.read(high)
    expected = np.concatenate([scipy.signal.resample_poly(a, 2, 1).astype(np.float32), b])

    actual, rate = load_audio({"audio_path": f"{low};{high}"}, resample_method="poly")

    assert rate == 16000
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)
