# Copyright 2026 Individual Contributor: Bo Ren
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

"""Structured audio references and compatibility with JSON-encoded settings."""

import json
import math

import numpy as np


def sample_audio_settings(settings, rng=None):
    """Resolve numeric ranges, retaining fixed categorical and boolean settings."""
    rng = np.random if rng is None else rng
    sampled = {}
    for key, value in settings.items():
        if isinstance(value, dict):
            sampled[key] = sample_audio_settings(value, rng)
        elif isinstance(value, list):
            if key == "rir_path":
                randint = rng.integers if hasattr(rng, "integers") else rng.randint
                sampled[key] = value[int(randint(0, len(value)))]
                continue
            low, high = value
            if low == high:
                sampled[key] = low
            elif key in {"aresample", "asetrate", "bitrate"}:
                randint = rng.integers if hasattr(rng, "integers") else rng.randint
                sampled[key] = int(randint(low, high + 1))
            else:
                sampled[key] = float(rng.uniform(low, high))
        else:
            sampled[key] = value
    return sampled


def _range_selector(value: dict) -> str:
    """Convert flat start/end fields to the existing selector syntax."""
    endpoints = []
    units = set()
    for endpoint in (value.get("start"), value.get("end")):
        if endpoint is None:
            endpoints.append(None)
            continue
        percent = isinstance(endpoint, str) and endpoint.endswith("%")
        if not percent and (isinstance(endpoint, bool) or not isinstance(endpoint, int | float)):
            raise ValueError("Audio range endpoints must be seconds, percentages or null")
        try:
            number = float(endpoint[:-1] if percent else endpoint)
        except ValueError as exc:
            raise ValueError("Invalid audio range endpoint") from exc
        if not math.isfinite(number):
            raise ValueError("Audio range endpoints must be finite")
        endpoints.append(number)
        units.add(percent)
    if len(units) > 1:
        raise ValueError("Audio range endpoints must use the same unit")
    percent = True in units
    start = 0.0 if endpoints[0] is None else endpoints[0]
    end = endpoints[1]
    if start < 0 or (percent and start >= 100):
        raise ValueError("Invalid audio range start")
    if percent:
        end = 100.0 if end is None else end
        end = end + 100 if end < 0 else end
        if not start < end <= 100:
            raise ValueError("Invalid audio range end")
    elif end is not None and end >= 0 and end <= start:
        raise ValueError("Audio range end must be greater than start")
    unit = "%" if percent else ""
    end_text = "" if end is None else f"{end}{unit}"
    return f"{start}{unit}:{end_text}"


# Numeric FFmpeg settings: minimum, maximum, integer-only.
FFMPEG_NUMERIC = {
    "aresample": (1, None, True),
    "asetrate": (1, None, True),
    "atempo": (0.5, 100, False),
    "volume": (0, None, False),
    "highpass": (1, None, False),
    "lowpass": (1, None, False),
}
FFMPEG_OPTIONS = {
    "equalizer": {"f": (1, None, False), "w": (0.001, None, False), "g": (-120, 120, False)},
    "aecho": {
        "in_gain": (0, 1, False),
        "out_gain": (0, 1, False),
        "delays": (0.001, 90000, False),
        "decays": (0, 1, False),
    },
    "adelay": {"delays": (0, None, False)},
    "acompressor": {
        "threshold": (0.000976, 1, False),
        "ratio": (1, 20, False),
        "attack": (0.01, 2000, False),
        "release": (0.01, 9000, False),
        "makeup": (1, 64, False),
    },
    "alimiter": {"limit": (0.0625, 1, False), "attack": (0.1, 80, False), "release": (1, 8000, False)},
    "loudnorm": {"I": (-70, -5, False), "TP": (-9, 0, False), "LRA": (1, 50, False)},
    "afftdn": {"nr": (0.01, 97, False), "nf": (-80, -20, False)},
    "afade": {"d": (0.000001, None, False), "st": (0, None, False)},
    "apad": {"pad_dur": (0, None, False)},
    "anoisesrc": {},
    # libopus accepts bitrates in bits/second; only expose a real codec round trip.
    "opus": {"bitrate": (6000, 510000, True)},
}
FFMPEG_CHOICES = {
    "equalizer": {"t": {"q", "h", "o", "s", "k"}},
    "afade": {"t": {"in", "out"}},
    "anoisesrc": {"color": {"white", "pink", "brown", "blue", "violet", "velvet"}},
}
FFMPEG_FLAGS = {"alimiter": {"level", "latency"}, "adelay": {"all"}}
AUDIO_AUGMENT_FIELDS = set(FFMPEG_NUMERIC) | set(FFMPEG_OPTIONS) | {"snr", "areverse", "reverb"}


def _validate_number(value, name, bounds):
    minimum, maximum, integer = bounds
    values = value if isinstance(value, list) else [value]
    if isinstance(value, list) and len(value) != 2:
        raise ValueError(f"{name} requires [min, max]")
    for number in values:
        if (
            isinstance(number, bool)
            or not isinstance(number, int if integer else int | float)
            or not math.isfinite(number)
            or (minimum is not None and number < minimum)
            or (maximum is not None and number > maximum)
        ):
            kind = "integers" if integer else "numbers"
            raise ValueError(f"{name} requires finite {kind} within [{minimum}, {maximum}]")
    if len(values) == 2 and values[0] > values[1]:
        raise ValueError(f"{name} requires min <= max")


def parse_audio_spec(source: str | dict) -> dict | None:
    """Validate named FFmpeg settings; return None for an existing plain path."""
    optional = AUDIO_AUGMENT_FIELDS | {"start", "end"}
    if isinstance(source, dict):
        # Arrow inserts null fields when aligning heterogeneous source schemas.
        spec = {key: value for key, value in source.items() if value is not None or key not in optional}
        spec = {
            key: {
                k: v
                for k, v in value.items()
                if v is not None
                or k
                not in (FFMPEG_OPTIONS[key].keys() | FFMPEG_CHOICES.get(key, {}).keys() | FFMPEG_FLAGS.get(key, set()))
            }
            if key in FFMPEG_OPTIONS and isinstance(value, dict)
            else value
            for key, value in spec.items()
        }
    else:
        if not isinstance(source, str) or not source.lstrip().startswith("{"):
            return None
        try:
            spec = json.loads(source)
        except ValueError as exc:
            raise ValueError("Invalid JSON audio reference; place time selectors inside audio_path") from exc
    unknown = spec.keys() - optional - {"audio_path"}
    if unknown:
        raise ValueError(f"Unsupported audio augmentation fields: {sorted(unknown)}")
    if not isinstance(spec.get("audio_path"), str) or not spec["audio_path"].strip():
        raise ValueError("JSON audio reference requires a non-empty audio_path string")
    if "reverb" in spec:
        value = spec["reverb"]
        if not isinstance(value, dict):
            raise ValueError("reverb requires rir_path or manifest, and optional wet")
        value = {k: v for k, v in value.items() if v is not None or k not in {"rir_path", "manifest", "wet"}}
        if value.keys() - {"rir_path", "manifest", "wet"} or ("rir_path" in value) == ("manifest" in value):
            raise ValueError("reverb requires exactly one of rir_path or manifest, and optional wet")
        paths = value.get("rir_path", value.get("manifest"))
        paths = paths if isinstance(paths, list) and "rir_path" in value else [paths]
        if not paths or any(not isinstance(path, str) or not path.strip() for path in paths):
            raise ValueError("reverb paths must be non-empty strings (rir_path also accepts a non-empty list)")
        if "wet" in value:
            _validate_number(value["wet"], "reverb.wet", (0, 1, False))
        spec["reverb"] = value
    for name, bounds in FFMPEG_NUMERIC.items():
        if name in spec:
            _validate_number(spec[name], name, bounds)
    if "snr" in spec:
        _validate_number(spec["snr"], "snr", (None, None, False))
    if "areverse" in spec and not isinstance(spec["areverse"], bool):
        raise ValueError("areverse must be true or false")
    for name, options in FFMPEG_OPTIONS.items():
        if name not in spec:
            continue
        value = spec[name]
        choices = FFMPEG_CHOICES.get(name, {})
        flags = FFMPEG_FLAGS.get(name, set())
        if not isinstance(value, dict) or value.keys() - options.keys() - choices.keys() - flags:
            raise ValueError(f"Unsupported {name} options; expected {sorted(options.keys() | choices.keys() | flags)}")
        for key, setting in value.items():
            if key in options:
                _validate_number(setting, f"{name}.{key}", options[key])
            elif key in flags:
                if not isinstance(setting, bool):
                    raise ValueError(f"{name}.{key} must be true or false")
            elif not isinstance(setting, str) or setting not in choices[key]:
                raise ValueError(f"Unsupported {name}.{key}: {setting!r}")
        if name == "apad" and "pad_dur" not in value:
            raise ValueError("apad requires finite pad_dur")
        if name == "opus" and "bitrate" not in value:
            raise ValueError("opus requires bitrate in bits/second")
    if "anoisesrc" in spec and "snr" not in spec:
        raise ValueError("anoisesrc requires snr")
    if any(key in spec for key in ("start", "end")):
        _range_selector(spec)
    return spec


def canonical_audio_spec(spec):
    """Normalize numeric types so sampled scalars share an Arrow schema."""

    def as_number(value, bounds):
        kind = int if bounds[2] else float
        return [kind(item) for item in value] if isinstance(value, list) else kind(value)

    result = dict(spec)
    for key in FFMPEG_NUMERIC.keys() & result.keys():
        result[key] = as_number(result[key], FFMPEG_NUMERIC[key])
    if "snr" in result:
        result["snr"] = as_number(result["snr"], (None, None, False))
    if "reverb" in result:
        result["reverb"] = dict(result["reverb"])
        if "wet" in result["reverb"]:
            result["reverb"]["wet"] = as_number(result["reverb"]["wet"], (0, 1, False))
    for key in FFMPEG_OPTIONS.keys() & result.keys():
        result[key] = {
            name: as_number(value, FFMPEG_OPTIONS[key][name]) if name in FFMPEG_OPTIONS[key] else value
            for name, value in result[key].items()
        }
    return result


def audio_spec_source(spec: dict) -> str:
    """Apply flat start/end selection to the enclosed audio_path."""
    source = spec["audio_path"]
    if any(key in spec for key in ("start", "end")):
        # Select relative to the complete concatenation, including its last file.
        if ";" in source:
            source += "#0%:100%"
        source += "#" + _range_selector(spec)
    return source


def map_audio_spec(source: str | dict, map_path) -> str | dict | None:
    """Rewrite an envelope's physical reference while retaining augmentation."""
    spec = parse_audio_spec(source)
    if spec is None:
        return None
    path = map_path(spec["audio_path"])
    if path == spec["audio_path"]:
        return source
    if isinstance(source, dict):
        return {**spec, "audio_path": path}
    return json.dumps({**spec, "audio_path": path})
