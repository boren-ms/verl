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
"""Measured-RIR convolution with fixed length, peak alignment and bounded wet mix."""

import io
import json
from functools import lru_cache

import blobfile as bf
import numpy as np
import soundfile as sf

from verl.audio_cache import localize_audio_source
from verl.audio_source import parse_audio_spec
from verl.audio_zip import read_zip_audio, split_zip_audio_source


@lru_cache(maxsize=16)
def _manifest_paths(path):
    with bf.BlobFile(path, "r") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("RIR manifest rows must be objects with an audio_path reference")
    paths = [row.get("audio_path") for row in rows]
    # Validate before selecting so corrupt entries cannot produce rare load failures.
    parse_audio_spec({"audio_path": "validation", "reverb": {"rir_path": paths}})
    if len(set(paths)) != len(paths):
        raise ValueError("RIR manifest must contain unique audio_path references")
    return tuple(paths)


def resolve_reverb_settings(settings):
    """Expand a manifest once before deterministic per-segment sampling."""
    settings = dict(settings)
    reverb = settings.get("reverb")
    if reverb is not None and "manifest" in reverb:
        reverb = dict(reverb)
        reverb["rir_path"] = list(_manifest_paths(reverb.pop("manifest")))
        settings["reverb"] = reverb
    return settings


@lru_cache(maxsize=128)
def _load_rir(path, rate):
    # Imported lazily to keep audio_ffmpeg -> audio_reverb acyclic.
    from recipe.phimm.utils.audio_ffmpeg import _process

    if split_zip_audio_source(path) is not None:
        source = io.BytesIO(read_zip_audio(path))
    else:
        source = localize_audio_source(path) if "://" in path else path
    rir, source_rate = sf.read(source, dtype="float64")
    if rir.ndim != 1 or not rir.size or not np.isfinite(rir).all():
        raise ValueError("RIR must be a non-empty, finite mono waveform")
    # Bound bad input memory/FFT cost; measured room responses should be short.
    if rir.size > 30 * source_rate:
        raise ValueError("RIR must not exceed 30 seconds")
    if source_rate != rate:
        rir, _, _ = _process(rir, source_rate, [f"aresample={rate}"], output_rate=rate)
    energy = float(np.dot(rir, rir))
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("RIR must have finite, positive energy")
    peak = int(np.argmax(np.abs(rir)))
    rir = rir / np.sqrt(energy)
    rir.setflags(write=False)
    return rir, peak


def reverberate(data, rate, settings):
    """Convolve all channels independently; align direct peak and retain N samples.

    Normalize the wet waveform RMS to the dry waveform before mixing. ``wet=1``
    is fully reverberant; ``wet=0`` returns dry audio without reading the RIR.
    The tail beyond the original segment boundary is discarded, never appended.
    """
    wet = settings.get("wet", 1.0)
    if wet == 0 or not data.size:
        return data
    rir, peak = _load_rir(settings["rir_path"], rate)
    size = 1 << (len(data) + len(rir) - 2).bit_length()
    response = np.fft.rfft(rir, n=size)
    if data.ndim == 2:
        response = response[:, None]
    convolved = np.fft.irfft(np.fft.rfft(data, n=size, axis=0) * response, n=size, axis=0)
    convolved = convolved[peak : peak + len(data)]
    dry_power = np.mean(np.square(data), axis=0)
    wet_power = np.mean(np.square(convolved), axis=0)
    gain = np.sqrt(np.divide(dry_power, wet_power, out=np.zeros_like(dry_power), where=wet_power > 0))
    return (1.0 - wet) * data + wet * convolved * gain
