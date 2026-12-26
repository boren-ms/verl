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
import io
import logging
from pathlib import Path
from threading import RLock

import blobfile as bf
import numpy as np
import soundfile as sf
from cachetools import FIFOCache, cached

from recipe.phimm.data.chunk import load_chunk_example, load_chunk_sample
from recipe.phimm.utils.audio_ffmpeg import postprocess_audio
from verl.audio_cache import localize_audio_source, split_audio_sources
from verl.audio_chunk import chunk_wav_layout, read_chunk_audio, read_chunk_wav_frames, split_chunk_audio_source
from verl.audio_source import AUDIO_AUGMENT_FIELDS, audio_spec_source, parse_audio_spec
from verl.audio_zip import read_zip_audio, split_zip_audio_source

logger = logging.getLogger(__name__)


TARGET_SAMPLE_RATE = 16000
MIN_AUDIO_DURATION = 0.16
# Resampler for audio that is not already 16 kHz, in training and evaluation alike. "poly" is
# scipy.signal.resample_poly, the MoE LogFbankProcessor / vLLM qwen3_5_audio front end (default since
# 2026-12-15); "torchaudio" is the earlier verl loader (torchaudio.functional.resample), kept selectable
# through the resample_method argument for comparisons.
RESAMPLE_METHODS = ("torchaudio", "poly")
DEFAULT_RESAMPLE_METHOD = "poly"

# Default to indexed sample reads without retaining whole decoded chunks.
_chunk_load_mode = "indexed"


def _localize_remote_audio(file_path):
    return localize_audio_source(file_path)


def set_chunk_load_mode(mode: str):
    """Set the chunk loading strategy.

    Args:
        mode: "cached" to use load_chunk_example (ChunkManager, full chunk in memory),
              "sample" to use load_chunk_sample (seek-based, one connection per sample).
              "indexed" to cache byte offsets and read only the requested sample.
    """
    global _chunk_load_mode
    if mode not in ("cached", "sample", "indexed"):
        raise ValueError(f"Invalid chunk_load_mode: {mode!r}. Must be 'cached', 'sample' or 'indexed'.")
    _chunk_load_mode = mode
    logger.info("Chunk load mode set to: %s", mode)


@cached(FIFOCache(maxsize=100), lock=RLock())
def sf_read(file_path):
    """Load audio from a file."""
    # print("Audio file:", file_path)
    if split_chunk_audio_source(file_path) is not None:
        return sf.read(io.BytesIO(read_chunk_audio(file_path)))
    if split_zip_audio_source(file_path) is not None:
        return sf.read(io.BytesIO(read_zip_audio(file_path)))
    if "://" in file_path:
        return sf.read(_localize_remote_audio(file_path))

    if not bf.exists(file_path):
        raise FileNotFoundError(f"File {file_path} does not exist.")
    with bf.BlobFile(file_path, "rb") as f:
        return sf.read(f)


def sf_write(file_path, audio, sr):
    """Write audio to a file."""
    fmt = Path(file_path).suffix.lstrip(".").upper() or "WAV"
    with bf.BlobFile(file_path, "wb") as f:
        sf.write(f, audio, sr, format=fmt)


def resample_audio(x, fs, target_fs=TARGET_SAMPLE_RATE, method=None):
    """Resample to ``target_fs`` with the model loader's resampler; explicit effects use FFmpeg.

    ``method`` is "torchaudio" (torchaudio.functional.resample) or "poly" (scipy.signal.resample_poly with
    up/down reduced by their gcd, float32 output, as in MoE and the vLLM qwen3_5_audio front end); None uses
    DEFAULT_RESAMPLE_METHOD. Both treat a 2-D (samples, channels) input the same way and return
    (channels, samples).
    """
    method = method or DEFAULT_RESAMPLE_METHOD
    if method not in RESAMPLE_METHODS:
        raise ValueError(f"Invalid resample_method: {method!r}. Must be one of {RESAMPLE_METHODS}.")
    if fs != target_fs:
        waveform = x.T if x.ndim > 1 else x
        if method == "poly":
            import scipy.signal

            fs, target_fs = int(fs), int(target_fs)
            g = np.gcd(fs, target_fs)
            x = scipy.signal.resample_poly(waveform, target_fs // g, fs // g, axis=-1).astype(np.float32)
        else:
            import torch
            import torchaudio.functional as F

            x = F.resample(torch.from_numpy(waveform), fs, target_fs).numpy()
        fs = target_fs
    return x, fs


def limit_audio(x, fs, max_dur=None, min_dur=MIN_AUDIO_DURATION, resample_method=None):
    """Resample audio to 16 kHz and limit it to max_dur seconds."""
    assert x.ndim == 1, "Only mono audio is supported."
    x_dur = len(x) / fs
    if x_dur < min_dur:
        print(f"Padding audio {x_dur:.2f} ->  {min_dur:.2f} seconds.")
        pad_len = int(min_dur * fs) - len(x)
        pad_mode = "edge" if len(x) > 0 else "constant"
        x = np.pad(x, (0, pad_len), mode=pad_mode)

    if max_dur is not None and x_dur > max_dur:
        print(f"Truncating audio {x_dur:.2f} ->  {max_dur} seconds.")
        x = x[: int(max_dur * fs)]

    x, fs = resample_audio(x, fs, method=resample_method)
    assert fs == TARGET_SAMPLE_RATE, f"Sample rate should be {TARGET_SAMPLE_RATE} Hz."

    return x, fs


def _to_mono(data, source):
    if isinstance(data, np.ndarray) and data.ndim == 2:
        channels = data.shape[1]
        logger.warning("Non-mono audio (%d channels) from %s, converting to mono by averaging.", channels, source)
        data = data.mean(axis=1)
    return data


def _is_chunk_spec(path: str) -> bool:
    """Return True if ``path`` looks like a chunk spec ``file:<count>:<index>``."""
    parts = path.rsplit(":", 2)
    return len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit()


def _is_time_chunk_spec(path: str) -> bool:
    """Return True for ``file#<start>:<end>`` specs in seconds or percentages."""
    if "#" not in path:
        return False
    _, _, tail = path.rpartition("#")
    if ":" not in tail:
        return False
    s, _, e = tail.partition(":")
    try:
        _parse_range_endpoint(s)
        _parse_range_endpoint(e)
        return True
    except ValueError:
        return False


def _parse_range_endpoint(value: str, default=None):
    if not value:
        return default, False
    is_percent = value.endswith("%")
    number = float(value[:-1] if is_percent else value)
    return number, is_percent


def _resolve_rounded_audio_end(end, duration):
    # Original millisecond clip timestamps can round just past the WAV's final
    # sample. Read the available samples, as an array slice would, without
    # accepting a materially out-of-bounds selector or padding synthetic audio.
    if duration < end <= duration + 0.001:
        logger.warning("Reading rounded clip endpoint %.9f at audio EOF %.9f", end, duration)
        return duration
    return end


def get_audio_duration(source):
    """Read source duration, or preview the longest time-changing augmentation.

    Unaugmented sources use headers without decoding waveforms or ChunkManager.
    Archive references read only the selected encoded entry. Legacy chunk
    references use the byte index rather than ChunkManager. Ordinary remote
    files use a seekable BlobFile, preferring an existing local copy.
    """
    spec = parse_audio_spec(source)
    if spec is not None:
        if any(name in spec for name in ("asetrate", "atempo", "aecho", "adelay", "apad")):
            # Preview duration-changing effects at their longest configured settings.
            # Keep waveform loaders out of dataset transform fingerprints, which
            # would otherwise traverse their populated decode caches.
            from recipe.phimm.utils.audio import load_raw_audio
            from recipe.phimm.utils.audio_ffmpeg import duration_preview_spec

            data, rate = load_raw_audio({"audio_path": duration_preview_spec(spec)})
            return len(data) / rate
        # Resampling changes the sample count, not the intended duration.
        return get_audio_duration(audio_spec_source(spec))
    if _is_time_chunk_spec(source) and (";" not in source or _is_time_chunk_spec(source.rpartition("#")[0])):
        inner, _, tail = source.rpartition("#")
        duration = get_audio_duration(inner)
        s_str, _, e_str = tail.partition(":")
        start, start_percent = _parse_range_endpoint(s_str, default=0.0)
        end, end_percent = _parse_range_endpoint(e_str)
        if start_percent != end_percent:
            raise ValueError(f"Range endpoints must use the same unit: {tail!r}")
        limit = 100.0 if start_percent else duration
        end = limit if end is None else end
        if end < 0:
            end += limit
        if not start_percent and not e_str.startswith("-"):
            end = _resolve_rounded_audio_end(end, duration)
        if (
            not start_percent
            and e_str.startswith("-")
            and (start >= duration or end <= 0 or end <= start or end - start < MIN_AUDIO_DURATION)
        ):
            return duration
        if not 0 <= start < end <= limit:
            raise ValueError(f"Invalid audio range: {tail!r}")
        return (end - start) * duration / 100 if start_percent else end - start
    sources = split_audio_sources(source)
    if len(sources) > 1:
        return sum(get_audio_duration(path) for path in sources)

    if _is_chunk_spec(source):
        from recipe.phimm.data.indexed_chunk import chunk_audio_byte_references

        path, count, index = source.rsplit(":", 2)
        references = chunk_audio_byte_references(path, int(count))
        if not 0 <= int(index) < len(references):
            raise ValueError(f"Chunk index out of range: {source}")
        source = references[int(index)]
    if split_chunk_audio_source(source) is not None:
        wav_layout = chunk_wav_layout(source)
        if wav_layout is not None:
            return wav_layout.frames / wav_layout.sample_rate
        return sf.info(io.BytesIO(read_chunk_audio(source))).duration
    if split_zip_audio_source(source) is not None:
        return sf.info(io.BytesIO(read_zip_audio(source))).duration

    from verl.audio_cache import resolve_audio_source

    with bf.BlobFile(resolve_audio_source(source), "rb", streaming=True) as stream:
        return sf.info(stream).duration


def _load_time_chunk(spec):
    file_path, _, tail = spec.rpartition("#")
    s_str, _, e_str = tail.partition(":")
    start, start_is_percent = _parse_range_endpoint(s_str, default=0.0)
    end, end_is_percent = _parse_range_endpoint(e_str)
    if start_is_percent != end_is_percent:
        raise ValueError(f"Range endpoints must use the same unit: {tail!r}")

    chunk_audio = None
    wav_layout = None
    if not _is_time_chunk_spec(file_path) and split_chunk_audio_source(file_path) is not None:
        # Range-read uncompressed WAV payloads instead of decoding whole long recordings.
        wav_layout = chunk_wav_layout(file_path)
    if wav_layout is not None:
        sr = wav_layout.sample_rate
        frames = wav_layout.frames
    elif not _is_time_chunk_spec(file_path) and (
        split_chunk_audio_source(file_path) is not None or split_zip_audio_source(file_path) is not None
    ):
        chunk_audio, sr = sf_read(file_path)
        chunk_audio = np.asarray(chunk_audio)
        frames = len(chunk_audio)
    elif ";" in file_path:
        # Merge the source waveforms before applying the outer segment range.
        chunk_audio, sr = _load_audio_source(file_path)
        chunk_audio = np.asarray(chunk_audio)
        frames = len(chunk_audio)
    elif _is_time_chunk_spec(file_path) or _is_chunk_spec(file_path):
        chunk_audio, sr = _load_chunk(file_path)
        chunk_audio = np.asarray(chunk_audio)
        frames = len(chunk_audio)
    elif "://" in file_path:
        readable_path = _localize_remote_audio(file_path)
        info = sf.info(readable_path)
        sr = info.samplerate
        frames = info.frames
    else:
        if not bf.exists(file_path):
            raise FileNotFoundError(f"File {file_path} does not exist.")
        readable_path = file_path
        info = sf.info(readable_path)
        sr = info.samplerate
        frames = info.frames
    if start_is_percent:
        end = 100.0 if end is None else end
        if end < 0:
            end += 100.0
        if not 0 <= start < end <= 100.0:
            raise ValueError(f"Invalid audio range in percent: {tail!r}")
        start_frame = int(frames * start / 100)
        stop_frame = int(frames * end / 100)
    else:
        duration = frames / sr
        end = duration if end is None else end
        if end < 0:
            end += duration
        if not e_str.startswith("-"):
            end = _resolve_rounded_audio_end(end, duration)
        if e_str.startswith("-") and (start >= duration or end <= 0 or end <= start):
            logger.warning(
                "Skipping overlapping edge cuts %r for %.3fs audio %s",
                tail,
                duration,
                file_path,
            )
            start = 0.0
            end = duration
        elif e_str.startswith("-") and end - start < MIN_AUDIO_DURATION:
            logger.warning(
                "Skipping edge cuts %r that leave only %.3fs of %.3fs audio %s",
                tail,
                end - start,
                duration,
                file_path,
            )
            start = 0.0
            end = duration
        if not 0 <= start < end <= duration:
            raise ValueError(f"Invalid audio range in seconds: {tail!r}")
        start_frame = int(start * sr)
        # Keep the final sample when seconds-to-frames rounding falls just below
        # an integer (for example 2058.816 * 16000 == 32941055.999999996).
        stop_frame = frames if end == duration else int(end * sr)
    stop_frame = max(start_frame + 1, min(stop_frame, frames))
    if wav_layout is not None:
        return read_chunk_wav_frames(wav_layout, start_frame, stop_frame)
    if chunk_audio is not None:
        # Cached segments must not retain an entire decoded long parent through a view.
        return chunk_audio[start_frame:stop_frame].copy(), sr
    audio, sr = sf.read(readable_path, start=start_frame, stop=stop_frame)
    return audio, sr


def _load_chunk(spec):
    if _is_time_chunk_spec(spec):
        return _load_time_chunk(spec)
    if _chunk_load_mode == "indexed":
        from recipe.phimm.data.indexed_chunk import load_chunk_sample_indexed

        result = load_chunk_sample_indexed(spec)
    elif _chunk_load_mode == "sample":
        result = load_chunk_sample(spec)
    else:
        result = load_chunk_example(spec)
    if isinstance(result, list):
        result = result[0]  # "audios" chunk type returns list of (data, sr)
    return result


def _load_audio_source(source, resample_method=None):
    """Load one source, or concatenate semicolon-separated sources in order."""
    spec = parse_audio_spec(source)
    if spec is not None:
        data, sr = _load_audio_source(audio_spec_source(spec), resample_method)
        return postprocess_audio(
            data, sr, settings={key: value for key, value in spec.items() if key in AUDIO_AUGMENT_FIELDS}
        )
    # Apply an outer selector before splitting concatenated inner time ranges.
    if _is_time_chunk_spec(source) and _is_time_chunk_spec(source.rpartition("#")[0]):
        data, sr = _load_time_chunk(source)
        return _to_mono(data, source), sr
    sources = split_audio_sources(source)

    audios = []
    for path in sources:
        if _is_chunk_spec(path) or _is_time_chunk_spec(path):
            data, sr = _load_chunk(path)
        else:
            data, sr = sf_read(path)
        audios.append((_to_mono(data, path), sr))

    if len(audios) == 1:
        return audios[0]
    if len({sr for _, sr in audios}) > 1:
        audios = [resample_audio(data, sr, method=resample_method) for data, sr in audios]
    return np.concatenate([data for data, _ in audios]), audios[0][1]


def load_raw_audio(x, resample_method=None):
    """Load audio data from the input dictionary."""
    audio = x.get("audio")
    sr = x.get("sr")
    if audio is not None and sr is not None:
        return _to_mono(audio, "inline audio"), sr
    if isinstance(audio, dict):
        if audio.get("array") is not None and audio.get("sampling_rate") is not None:
            return _to_mono(np.asarray(audio["array"]), "inline audio"), audio["sampling_rate"]
        if audio.get("bytes") is not None:
            data, sr = sf.read(io.BytesIO(audio["bytes"]))
            return _to_mono(data, audio.get("path") or "embedded audio"), sr
    source = x.get("audio_path") or x.get("audio_file") or x.get("audio_chunk")
    if source:
        return _load_audio_source(source, resample_method)
    raise ValueError("No audio data found in the input dictionary.")


def load_audio(x, max_dur=None, min_dur=0.16, resample_method=None):
    """Load one segment and reject durations exceeding its configured limit.

    ``resample_method`` selects the resampler for non-16 kHz audio (see resample_audio).
    """
    data, fs = load_raw_audio(x, resample_method)
    if max_dur is not None and len(data) / fs > max_dur:
        raise ValueError(
            f"Audio segment duration {len(data) / fs:.6f}s exceeds max_audio_dur={max_dur}s; "
            "use shorter segments or set data.max_audio_dur=null"
        )
    return limit_audio(data, fs, max_dur=max_dur, min_dur=min_dur, resample_method=resample_method)
