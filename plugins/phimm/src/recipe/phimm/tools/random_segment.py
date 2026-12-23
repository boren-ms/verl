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
"""Reproducible, text-preserving random partitions of complete ASR recordings."""

import json
import math
import random
from collections.abc import Sequence
from numbers import Real

from recipe.phimm.utils.audio import get_audio_duration

from verl.audio_source import audio_spec_source, parse_audio_spec


def _validate_range(value, name, *, integers=False):
    if (
        isinstance(value, str | bytes)
        or not isinstance(value, Sequence)
        or len(value) != 2
        or any(
            isinstance(item, bool)
            or not isinstance(item, int if integers else Real)
            or not math.isfinite(item)
            or item <= 0
            for item in value
        )
        or value[0] > value[1]
    ):
        kind = "integers" if integers else "durations in seconds"
        raise ValueError(f"random_segment {name} requires [minimum, maximum] with positive finite {kind}")
    return value


def _segment_fractions(rng, count, minimum):
    weights = [rng.expovariate(1.0) for _ in range(count)]
    total = sum(weights)
    return [minimum + (1 - count * minimum) * weight / total for weight in weights]


def _length_fractions(rng, duration, lower, upper, min_segments):
    fractions = []
    remaining = duration
    while remaining > upper:
        length = rng.uniform(lower, upper)
        fractions.append(length / duration)
        remaining -= length
    fractions.append(remaining / duration)
    while len(fractions) < min_segments:
        index = max(range(len(fractions)), key=fractions.__getitem__)
        length = fractions[index] * duration
        cut = rng.uniform(lower, length - lower) if length >= 2 * lower else length / 2
        fractions[index : index + 1] = [cut / duration, (length - cut) / duration]
    return fractions


def random_segment(
    ds,
    *,
    segment_count=None,
    segment_len=None,
    min_segments=1,
    even_split=False,
    min_segment_fraction=None,
    seed=42,
    enabled=True,
    num_proc=None,
    duration_cache=None,
):
    """Replace audio_path with ordered percentage ranges without decoding audio.

    Each input row remains one sample with its original full reference. Random
    partitions are fixed by seed and row index when the dataset is prepared.
    ``segment_len`` defaults to None; if neither range is provided, use
    ``segment_count=(1, 2)``. Configure at most one non-null inclusive range:
    ``segment_count`` for counts, or ``segment_len`` for seconds. Only duration mode inspects
    ``audio_length`` or falls back to header IO. Its final remainder may be
    shorter than the lower duration bound, preserving the complete recording.
    In duration mode, ``min_segments`` can require additional cuts (2 means
    at least one cut). These split the longest segment, keeping the lower
    duration bound when possible and halving it otherwise. Short recordings
    can therefore produce segments below that bound. The default 1 preserves
    the existing duration partitions.
    ``even_split=True`` divides the sampled count into equal-duration segments
    and is supported only in count mode. ``min_segment_fraction`` defaults to
    0.1 for random cuts and 0 for even splits; it is not applied in duration
    mode. ``num_proc`` controls preparation workers only; partition
    randomness remains keyed by the original row index.
    """
    if not enabled:
        return ds
    if not isinstance(even_split, bool):
        raise ValueError("random_segment even_split must be a boolean")
    if isinstance(min_segments, bool) or not isinstance(min_segments, int) or min_segments < 1:
        raise ValueError("random_segment min_segments must be a positive integer")
    if segment_count is None and segment_len is None:
        segment_count = (1, 2)
    elif segment_count is not None and segment_len is not None:
        raise ValueError("random_segment requires exactly one non-null range: segment_count or segment_len")
    if segment_count is not None:
        if min_segments != 1:
            raise ValueError("random_segment min_segments applies only to segment_len mode")
        lower, upper = _validate_range(segment_count, "segment_count", integers=True)
        if min_segment_fraction is None:
            min_segment_fraction = 0 if even_split else 0.1
        if (
            isinstance(min_segment_fraction, bool)
            or not isinstance(min_segment_fraction, Real)
            or not math.isfinite(min_segment_fraction)
            or not 0 <= min_segment_fraction <= 1 / upper
        ):
            raise ValueError("random_segment min_segment_fraction must be between 0 and 1/segment_count[1]")
    else:
        if even_split:
            raise ValueError("random_segment even_split applies only to segment_count mode")
        lower, upper = _validate_range(segment_len, "segment_len")
        if min_segment_fraction not in (None, 0):
            raise ValueError("random_segment min_segment_fraction applies only to segment_count mode")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("random_segment seed must be an integer")

    def partition(row, index):
        source = row.get("audio_path") or row.get("audio_file") or row.get("audio_chunk")
        if not isinstance(source, str) or not source:
            raise ValueError("random_segment requires one non-empty audio source string per input row")
        rng = random.Random(seed + index)
        if segment_count is not None:
            count = rng.randint(lower, upper)
            fractions = [1 / count] * count if even_split else _segment_fractions(rng, count, min_segment_fraction)
        else:
            duration = row.get("audio_length")
            if duration is None and duration_cache is not None:
                duration = duration_cache.get(source)
            if duration is None:
                duration = get_audio_duration(source)
            if (
                isinstance(duration, bool)
                or not isinstance(duration, Real)
                or not math.isfinite(duration)
                or duration <= 0
            ):
                raise ValueError("random_segment audio_length must be a positive finite duration in seconds")
            fractions = _length_fractions(rng, duration, lower, upper, min_segments)
        bounds = [0.0]
        for fraction in fractions[:-1]:
            bounds.append(bounds[-1] + fraction * 100)
        bounds.append(100.0)
        # A full inner selector makes the outer range apply to the entire
        # concatenation, including when its last file has no selector yet.
        spec = parse_audio_spec(source)
        selected_source = audio_spec_source(spec) if spec is not None else source
        segment_source = f"{selected_source}#0%:100%" if ";" in selected_source else selected_source

        def segment_reference(start, end):
            path = f"{segment_source}#{start:.12g}%:{end:.12g}%"
            if spec is None:
                return path
            # Existing flat selection is folded into audio_path before partitioning.
            requirements = {key: value for key, value in spec.items() if key not in {"audio_path", "start", "end"}}
            return json.dumps({"audio_path": path, **requirements})

        return {"audio_path": [segment_reference(start, end) for start, end in zip(bounds, bounds[1:], strict=False)]}

    return ds.map(partition, with_indices=True, num_proc=num_proc, desc="Random audio segmentation")
