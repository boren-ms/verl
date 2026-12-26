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
"""Random segments preserve the inner original clip on byte-addressed audio."""

import io

import numpy as np
import pytest
import soundfile as sf

from recipe.phimm.utils import audio as audio_utils
from recipe.phimm.utils.audio import load_audio, load_raw_audio


@pytest.mark.parametrize("outer, first, last", [("1:3", 3, 5), ("25%:75%", 3, 5)])
def test_nested_time_range_on_chunk_payload(tmp_path, outer, first, last):
    sr = 16000
    waveform = np.linspace(-0.5, 0.5, 8 * sr, dtype=np.float32)
    encoded = io.BytesIO()
    sf.write(encoded, waveform, sr, format="WAV", subtype="FLOAT")
    payload = encoded.getvalue()
    archive = tmp_path / "chunk.audio"
    archive.write_bytes(b"prefix" + payload + b"suffix")
    source = f"{archive}!6:{len(payload)}#2:6#{outer}"

    actual, actual_sr = load_raw_audio({"audio_path": source})

    assert actual_sr == sr
    np.testing.assert_array_equal(actual, waveform[first * sr : last * sr])


@pytest.mark.parametrize("source", ["first.wav#0:300;second.wav#0:300", "parent.wav#0%:100%"])
def test_long_parent_segments_own_only_segment_memory(monkeypatch, source):
    sr = 16000
    parent = np.arange(600 * sr, dtype=np.float64)
    assert parent.nbytes == 76_800_000
    if ";" in source:
        original_loader = audio_utils._load_audio_source
        monkeypatch.setattr(
            audio_utils,
            "_load_audio_source",
            lambda path, *args: (parent, sr) if path == source else original_loader(path, *args),
        )
    else:
        monkeypatch.setattr(audio_utils, "_load_chunk", lambda *args: (parent, sr))

    segments = []
    for start, end in [(0, 5), (5, 10)]:
        segment, actual_sr = load_audio({"audio_path": f"{source}#{start}%:{end}%"})
        assert actual_sr == sr
        assert segment.base is None
        assert segment.flags.owndata
        assert segment.nbytes == 3_840_000
        assert not np.shares_memory(segment, parent)
        np.testing.assert_array_equal(segment, parent[start * 6 * sr : end * 6 * sr])
        segments.append(segment)
    assert not np.shares_memory(*segments)
