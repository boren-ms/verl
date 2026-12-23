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
"""Run waveform postprocessing through FFmpeg subprocesses."""

import io
import math
import os
import re
import subprocess

import numpy as np
import soundfile as sf

from verl.audio_source import sample_audio_settings


def _ffmpeg_output(arguments, payload=None, *, measure=False):
    command = [
        os.environ.get("FFMPEG_BINARY", "ffmpeg"),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "info" if measure else "error",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        *arguments,
    ]
    try:
        result = subprocess.run(command, input=payload, capture_output=True, check=True, timeout=60)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Audio postprocessing requires ffmpeg on PATH, or FFMPEG_BINARY set to its executable"
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"FFmpeg audio postprocessing failed: {exc.stderr.decode(errors='replace')[-4000:]}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("FFmpeg audio postprocessing timed out after 60 seconds") from exc
    return result


def _run_ffmpeg(arguments, payload=None, *, measure=False):
    result = _ffmpeg_output([*arguments, "-c:a", "pcm_f64le", "-f", "wav", "pipe:1"], payload, measure=measure)
    data, rate = sf.read(io.BytesIO(result.stdout), dtype="float64")
    rms_db = None
    if measure:
        levels = re.findall(r"RMS level dB:\s*([-+\w.]+)", result.stderr.decode(errors="replace"))
        if not levels:
            raise RuntimeError("FFmpeg astats did not report RMS level")
        rms_db = float(levels[-1])  # Last entry is the overall measurement.
    return data, rate, rms_db


def _opus_roundtrip(data, rate, bitrate, *, measure=False):
    """Apply actual lossy coding, restoring the input rate and exact sample count."""
    channels = 1 if data.ndim == 1 else data.shape[1]
    encoded = _ffmpeg_output(
        [
            "-f",
            "f64le",
            "-ar",
            str(rate),
            "-ac",
            str(channels),
            "-i",
            "pipe:0",
            "-ar",
            "48000",
            "-c:a",
            "libopus",
            "-application",
            "voip",
            "-b:a",
            str(bitrate),
            "-vbr",
            "off",
            "-f",
            "ogg",
            "pipe:1",
        ],
        np.asarray(data, dtype="<f8").tobytes(),
    ).stdout
    # Ogg carries Opus pre-skip/end trimming. Resolve any resampling rounding at
    # the end only; do not shift speech or expose codec padding to the trainer.
    filters = [
        f"aresample={rate}",
        f"apad=whole_len={len(data)}",
        f"atrim=end_sample={len(data)}",
        *(["astats=metadata=0:reset=0"] if measure else []),
    ]
    return _run_ffmpeg(["-f", "ogg", "-i", "pipe:0", "-af", ",".join(filters)], encoded, measure=measure)


def _process(data, rate, filters, *, measure=False, output_rate=None):
    channels = 1 if data.ndim == 1 else data.shape[1]
    chain = [*filters, *(["astats=metadata=0:reset=0"] if measure else [])]
    arguments = ["-f", "f64le", "-ar", str(rate), "-ac", str(channels), "-i", "pipe:0"]
    if chain:
        arguments += ["-af", ",".join(chain)]
    if output_rate is not None:
        arguments += ["-ar", str(output_rate)]
    return _run_ffmpeg(arguments, np.asarray(data, dtype="<f8").tobytes(), measure=measure)


def _filter_chain(settings, rate):
    chain = []
    if "aresample" in settings:
        rate = settings["aresample"]
        chain.append(f"aresample={rate}")
    if "asetrate" in settings:
        rate = settings["asetrate"]
        chain.append(f"asetrate={rate}")
    for name in (
        "highpass",
        "lowpass",
        "equalizer",
        "atempo",
        "volume",
        "aecho",
        "adelay",
        "acompressor",
        "alimiter",
        "loudnorm",
        "afftdn",
        "apad",
        "afade",
    ):
        if name not in settings:
            continue
        value = settings[name]
        if name in {"highpass", "lowpass"} and value >= rate / 2:
            raise ValueError(f"{name} cutoff must be below Nyquist ({rate / 2} Hz)")
        if isinstance(value, dict):
            options = dict(value)
            if name == "equalizer":
                options.setdefault("t", "q")
            # Fade out relative to the actual clip end without a duration probe.
            if name == "afade" and options.get("t") == "out" and "st" not in options:
                options["t"] = "in"
                args = ":".join(f"{k}={int(v) if isinstance(v, bool) else v}" for k, v in options.items())
                chain.extend(["areverse", f"afade={args}", "areverse"])
                continue
            args = ":".join(f"{k}={int(v) if isinstance(v, bool) else v}" for k, v in options.items())
            chain.append(f"{name}={args}" if args else name)
        elif name == "volume":
            chain.append(f"volume={value}:precision=double")
        else:
            chain.append(f"{name}={value}")
    if settings.get("areverse"):
        chain.append("areverse")
    return chain, rate


def duration_preview_spec(spec):
    """Choose duration-maximizing bounds without drawing augmentation randomness.

    This is a conservative duration preview for data preparation. Actual
    durations are read from each processed waveform during training.
    """
    preview = {key: spec[key] for key in ("audio_path", "start", "end") if key in spec}
    for name in ("aresample", "asetrate", "atempo", "aecho", "adelay", "apad"):
        if name not in spec:
            continue
        value = spec[name]
        if isinstance(value, dict):
            preview[name] = {
                key: setting[-1] if isinstance(setting, list) else setting for key, setting in value.items()
            }
        elif isinstance(value, list):
            preview[name] = value[0] if name in {"asetrate", "atempo"} else value[1]
        else:
            preview[name] = value
    return preview


def postprocess_audio(data, rate, *, target_rate=None, settings=None):
    """Apply stored settings; resolve ranges in direct, unmapped references if needed."""
    settings = dict(settings or {})
    if target_rate is not None and target_rate != rate:
        settings["aresample"] = target_rate
    if not settings:
        return data, rate
    if "reverb" in settings:
        from recipe.phimm.utils.audio_reverb import resolve_reverb_settings

        settings = resolve_reverb_settings(settings)
    sampled = sample_audio_settings(settings)
    chain, output_rate = _filter_chain(sampled, rate)
    if not chain and not {"snr", "opus", "reverb"}.intersection(sampled):
        return data, rate
    if not data.size:
        return data, output_rate
    dtype = data.dtype
    processed, rate, signal_db = _process(data, rate, chain, measure="snr" in sampled, output_rate=output_rate)
    if "reverb" in sampled and processed.size:
        from recipe.phimm.utils.audio_reverb import reverberate

        processed = reverberate(processed, rate, sampled["reverb"])
        if "snr" in sampled:
            processed, rate, signal_db = _process(processed, rate, [], measure=True)
    if "opus" in sampled and processed.size:
        processed, rate, signal_db = _opus_roundtrip(
            processed, rate, sampled["opus"]["bitrate"], measure="snr" in sampled
        )
    if "snr" in sampled and processed.size and signal_db != -math.inf:
        if not math.isfinite(signal_db):
            raise ValueError("Cannot add SNR noise to audio with non-finite signal power")
        snr_db = sampled["snr"]
        seed = int(np.random.randint(1, 2**31))
        color = sampled.get("anoisesrc", {}).get("color", "white")
        noise, _, noise_db = _run_ffmpeg(
            [
                "-f",
                "lavfi",
                "-i",
                f"anoisesrc=r={rate}:color={color}:seed={seed}",
                "-af",
                f"atrim=end_sample={len(processed)},astats=metadata=0:reset=0",
            ],
            measure=True,
        )
        gain = 10.0 ** ((signal_db - noise_db - snr_db) / 20.0)
        paired = np.column_stack((processed, noise))
        processed, rate, _ = _process(paired, rate, [f"pan=mono|c0=c0+{gain:.17g}*c1"])
    return processed.astype(dtype, copy=False), rate
