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
"""Time-ranged chunk WAV payloads are range-read and match decoding the whole payload."""

import io
import struct

import numpy as np
import pytest
import soundfile as sf

from recipe.phimm.utils import audio as audio_mod
from recipe.phimm.utils.audio import get_audio_duration, load_raw_audio
from verl.audio_chunk import chunk_wav_layout, parse_chunk_wav_layout


def _payload(sr, frames, subtype, channels=1, fmt="WAV", seed=0):
    rng = np.random.default_rng(seed)
    data = rng.uniform(-0.9, 0.9, size=(frames, channels) if channels > 1 else frames)
    buf = io.BytesIO()
    sf.write(buf, data, sr, subtype=subtype, format=fmt)
    return buf.getvalue()


def _chunk(tmp_path, payload, prefix=17):
    path = tmp_path / "x.audio"
    path.write_bytes(b"h" * prefix + payload + b"tail-bytes")
    return f"{path}!{prefix}:{len(payload)}"


def _whole_payload_load(monkeypatch, source):
    with monkeypatch.context() as m:
        m.setattr(audio_mod, "chunk_wav_layout", lambda _: None)
        return load_raw_audio({"audio_path": source})


@pytest.mark.parametrize(
    "sr,frames,subtype,channels",
    [
        (8000, 8000 * 7 + 3, "PCM_16", 1),
        (16000, 16000 * 5 + 1, "ULAW", 1),
        (16000, 16000 * 4, "FLOAT", 1),
        (16000, 16000 * 4 + 5, "PCM_24", 2),
        (16000, 16000 * 4, "ALAW", 1),
    ],
)
@pytest.mark.parametrize("selector", ["0.19:3.35", "1.2:-0.5", "2.5:", "0:0.16"])
def test_range_read_matches_whole_payload(tmp_path, monkeypatch, sr, frames, subtype, channels, selector):
    chunk_wav_layout.cache_clear()
    base = _chunk(tmp_path, _payload(sr, frames, subtype, channels))
    layout = chunk_wav_layout(base)
    assert layout is not None and layout.frames == frames and layout.sample_rate == sr
    source = f"{base}#{selector}"
    got, got_sr = load_raw_audio({"audio_path": source})
    want, want_sr = _whole_payload_load(monkeypatch, source)
    assert got_sr == want_sr == sr
    np.testing.assert_array_equal(got, want)
    assert get_audio_duration(base) == pytest.approx(frames / sr)


def test_compressed_payload_falls_back_to_whole_read(tmp_path, monkeypatch):
    chunk_wav_layout.cache_clear()
    base = _chunk(tmp_path, _payload(16000, 16000 * 3, "PCM_16", fmt="FLAC"))
    assert chunk_wav_layout(base) is None
    got, sr = load_raw_audio({"audio_path": f"{base}#0.5:1.5"})
    assert sr == 16000 and len(got) == 16000


def test_range_read_fetches_only_the_segment(tmp_path, monkeypatch):
    chunk_wav_layout.cache_clear()
    base = _chunk(tmp_path, _payload(16000, 16000 * 60, "PCM_16"))
    calls = []
    real = audio_mod.read_chunk_wav_frames

    def spy(layout, start, stop):
        calls.append((start, stop))
        return real(layout, start, stop)

    monkeypatch.setattr(audio_mod, "read_chunk_wav_frames", spy)
    monkeypatch.setattr(audio_mod, "read_chunk_audio", lambda _: pytest.fail("whole payload read"))
    got, _ = load_raw_audio({"audio_path": f"{base}#10:12"})
    assert calls == [(160000, 192000)] and len(got) == 32000


def test_layout_rejects_non_wav_and_truncated_headers():
    assert parse_chunk_wav_layout(b"fLaC" + b"\0" * 60, "p", 0, 64) is None
    wav = _payload(16000, 100, "PCM_16")
    assert parse_chunk_wav_layout(wav[:30], "p", 0, len(wav)) is None
    layout = parse_chunk_wav_layout(wav, "p", 5, len(wav))
    assert layout.frames == 100 and layout.data_offset == 5 + wav.index(b"data") + 8


@pytest.mark.parametrize("subtype", ["PCM_16", "ULAW"])
def test_odd_length_fmt_chunk_preserves_riff_padding(tmp_path, monkeypatch, subtype):
    chunk_wav_layout.cache_clear()
    wav = _payload(16000, 16000, subtype)
    fmt_start = wav.index(b"fmt ")
    old_fmt_size = int.from_bytes(wav[fmt_start + 4 : fmt_start + 8], "little")
    # WAVEFORMATEX: 16 base bytes, cbSize=1, and one byte of extension data.
    fmt = wav[fmt_start + 8 : fmt_start + 24] + struct.pack("<H", 1) + b"\0"
    following = fmt_start + 8 + old_fmt_size + (old_fmt_size & 1)
    body = wav[8:fmt_start] + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"\0" + wav[following:]
    payload = b"RIFF" + struct.pack("<I", len(body)) + body
    source = f"{_chunk(tmp_path, payload)}#0.1:0.2000625"
    with monkeypatch.context() as context:
        context.setattr(audio_mod, "read_chunk_audio", lambda _: pytest.fail("whole payload read"))
        got, rate = load_raw_audio({"audio_path": source})
    want, want_rate = _whole_payload_load(monkeypatch, source)
    assert rate == want_rate == 16000
    assert len(got) == 1601
    np.testing.assert_array_equal(got, want)
