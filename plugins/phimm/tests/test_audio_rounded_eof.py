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
"""Original millisecond selectors retain every available sample at rounded EOF."""

import numpy as np
import pytest
import soundfile as sf

from recipe.phimm.utils.audio import get_audio_duration, load_raw_audio


def test_original_two_sample_eof_overrun_preserves_waveform(tmp_path):
    sr = 16000
    waveform = np.linspace(-0.5, 0.5, 4966398, dtype=np.float32)
    path = tmp_path / "original.wav"
    sf.write(path, waveform, sr, subtype="FLOAT")
    source = f"{path}#300.0:310.4"

    actual, actual_sr = load_raw_audio({"audio_path": source})

    assert actual_sr == sr
    np.testing.assert_array_equal(actual, waveform[300 * sr :])
    assert get_audio_duration(source) == pytest.approx(len(actual) / sr)


@pytest.mark.parametrize("tail", ["0:1.002", "0%:100.01%", "1:1.0001", "-0.1:1"])
def test_invalid_ranges_still_rejected(tmp_path, tail):
    path = tmp_path / "one_second.wav"
    sf.write(path, np.zeros(16000), 16000)
    source = f"{path}#{tail}"

    with pytest.raises(ValueError, match="Invalid audio range"):
        load_raw_audio({"audio_path": source})
    with pytest.raises(ValueError, match="Invalid audio range"):
        get_audio_duration(source)


def test_in_bounds_endpoint_does_not_change_samples(tmp_path):
    waveform = np.linspace(-0.5, 0.5, 16000, dtype=np.float32)
    path = tmp_path / "one_second.wav"
    sf.write(path, waveform, 16000, subtype="FLOAT")

    actual, _ = load_raw_audio({"audio_path": f"{path}#0.25:0.75"})

    np.testing.assert_array_equal(actual, waveform[4000:12000])
