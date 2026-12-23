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
"""The torchaudio resampler stays selectable and bit-identical to the earlier verl loader."""

import numpy as np
import pytest
import soundfile as sf
import torch
import torchaudio.functional as audio_functional

from recipe.phimm.utils.audio import load_audio, resample_audio


@pytest.mark.parametrize("rate", [8000, 44100, 48000])
def test_plain_audio_keeps_legacy_model_resampling(tmp_path, rate):
    rng = np.random.default_rng(42)
    source = rng.normal(0, 0.1, rate // 3)
    path = tmp_path / "source.wav"
    sf.write(path, source, rate, subtype="PCM_16")
    decoded, _ = sf.read(path)
    expected = audio_functional.resample(torch.from_numpy(decoded), rate, 16000).numpy()

    actual, actual_rate = load_audio({"audio_path": str(path)}, resample_method="torchaudio")

    assert actual_rate == 16000
    np.testing.assert_array_equal(actual, expected)


def test_target_rate_audio_keeps_original_samples():
    source = np.random.default_rng(42).normal(size=1600)

    actual, rate = resample_audio(source, 16000, method="torchaudio")

    assert rate == 16000
    assert actual is source
