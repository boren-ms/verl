"""停顿诊断的区间、声学分类与静音 oracle；不运行解码或训练。"""

import collections
import math
from bisect import bisect_left, bisect_right

import numpy as np
from core import union_intervals

FRAME_SECONDS = 512 / 16000
PAUSE_DEFINITION = "pause-diagnosis-20261218-v1"


def reference_activity(reference, duration):
    return union_intervals(
        [
            (max(0.0, item["start"]), min(duration, item["end"]))
            for item in reference
            if min(duration, item["end"]) > max(0.0, item["start"])
        ]
    )


def fa_intervals(reference, hypothesis, duration):
    activity = reference_activity(reference, duration)
    starts = [start for start, end in activity]
    ends = [end for start, end in activity]
    interiors = []
    for segment in hypothesis:
        start, end = max(0.0, segment["start"]), min(duration, segment["end"])
        first = bisect_right(ends, start)
        last = bisect_left(starts, end) - 1
        if end > start and first <= last:
            interiors.append(
                dict(start=max(start, starts[first]), end=min(end, ends[last]), speaker=segment["speaker"])
            )
    events = collections.defaultdict(list)
    for category, segments in enumerate((reference, hypothesis, interiors)):
        for segment in segments:
            start, end = max(0.0, segment["start"]), min(duration, segment["end"])
            if end > start:
                events[start].append((category, segment["speaker"], 1))
                events[end].append((category, segment["speaker"], -1))
    active = [collections.Counter() for _ in range(3)]
    pieces = collections.defaultdict(list)
    other = 0.0
    previous = 0.0
    for timestamp, changes in sorted(events.items()):
        width = timestamp - previous
        references = sum(count > 0 for count in active[0].values())
        speakers = [speaker for speaker, count in active[1].items() if count > 0]
        if references:
            other += width * max(0, len(speakers) - references)
        elif width > 0:
            for speaker in speakers:
                category = "interior" if active[2][speaker] > 0 else "edge"
                intervals = pieces[(speaker, category)]
                if intervals and math.isclose(intervals[-1][1], previous, abs_tol=1e-9):
                    intervals[-1][1] = timestamp
                else:
                    intervals.append([previous, timestamp])
        for category, speaker, delta in changes:
            active[category][speaker] += delta
        previous = timestamp
    result = [
        dict(start=start, end=end, speaker=speaker, category=category, duration_s=end - start)
        for (speaker, category), intervals in pieces.items()
        for start, end in intervals
    ]
    return sorted(result, key=lambda item: (item["start"], item["end"], item["speaker"])), other


def overlap_weights(start, end, frame_count, audio_duration):
    first = max(0, int(math.floor(start / FRAME_SECONDS)))
    last = min(frame_count, int(math.ceil(end / FRAME_SECONDS)))
    indices = np.arange(first, last)
    left = np.maximum(start, indices * FRAME_SECONDS)
    right = np.minimum(min(end, audio_duration), (indices + 1) * FRAME_SECONDS)
    return slice(first, last), np.maximum(0, right - left)


def weighted_median(values, weights):
    valid = weights > 0
    if not valid.any():
        raise ValueError("No positive acoustic frame duration")
    values, weights = values[valid], weights[valid]
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cumulative, cumulative[-1] / 2)]])


def energy_references(energy, reference, duration, audio_duration):
    weights = np.zeros(len(energy), dtype=np.float64)
    for start, end in reference_activity(reference, duration):
        selection, overlap = overlap_weights(start, end, len(energy), audio_duration)
        weights[selection] += overlap
    noise = float(np.percentile(energy, 10))
    speech = weighted_median(energy, weights)
    return noise, speech


def acoustic_features(start, end, energy, probabilities, noise, speech, audio_duration):
    selection, weights = overlap_weights(start, end, len(energy), audio_duration)
    total = float(weights.sum())
    if total < end - start - 0.002 or total <= 0:
        raise ValueError("FA interval extends outside available audio")
    local_energy = energy[selection]
    near_floor = float(weights[local_energy <= noise + 3].sum() / total)
    high_energy = float(weights[local_energy > noise + 6].sum() / total)
    median = weighted_median(local_energy, weights)
    result = dict(
        energy_dbfs=median,
        energy_above_noise_db=median - noise,
        energy_relative_speech_db=median - speech,
        energy_near_floor_fraction=near_floor,
        energy_high_fraction=high_energy,
        measured_s=total,
        unmeasured_s=max(0.0, end - start - total),
    )
    if probabilities is None:
        quiet, voiced = near_floor, high_energy
        result.update(vad_quiet_fraction=None, vad_mean_probability=None)
    else:
        local_probabilities = probabilities[selection]
        quiet = float(weights[local_probabilities < 0.5].sum() / total)
        voiced = 1 - quiet
        result.update(
            vad_quiet_fraction=quiet, vad_mean_probability=float(np.average(local_probabilities, weights=weights))
        )
    if quiet >= 0.8 - 1e-12 and near_floor >= 0.8 - 1e-12:
        label = "silence"
    elif voiced >= 0.8 - 1e-12:
        label = "voiced"
    else:
        label = "intermediate"
    return dict(result, label=label)


def subtract_intervals(start, end, gaps):
    cursor = start
    result = []
    for left, right in gaps:
        if right <= cursor or left >= end:
            continue
        if left > cursor:
            result.append((cursor, min(left, end)))
        cursor = max(cursor, right)
    if cursor < end:
        result.append((cursor, end))
    return result


def candidate_gaps(reference, duration):
    activity = reference_activity(reference, duration)
    return [
        (left[1], right[0])
        for left, right in zip(activity, activity[1:], strict=False)
        if right[0] - left[1] >= 0.2 - 1e-9
    ]


def silence_oracle(hypothesis, gap_labels):
    result = []
    for segment in hypothesis:
        selected = [
            (gap["start"], gap["end"])
            for gap in gap_labels
            if gap["label"] == "silence"
            and segment["start"] <= gap["start"] + 1e-9
            and segment["end"] >= gap["end"] - 1e-9
        ]
        for start, end in subtract_intervals(segment["start"], segment["end"], selected):
            result.append(dict(start=start, end=end, speaker=segment["speaker"]))
    return result


def duration_bin(duration):
    if duration < 0.2 - 1e-9:
        return "<0.2"
    if duration < 0.5 - 1e-9:
        return "0.2-0.5"
    if duration < 1 - 1e-9:
        return "0.5-1"
    if duration <= 2 + 1e-9:
        return "1-2"
    return ">2"


def boundary_features(start, end, words):
    boundaries = sorted(float(word[key]) for word in words for key in ("start", "end"))
    if not boundaries:
        return dict(word_boundary_distance_s=None, interval_boundary_distance_s=None, voiced_subtype="unavailable")
    midpoint = (start + end) / 2
    midpoint_distance = min(abs(boundary - midpoint) for boundary in boundaries)
    interval_distance = min(max(start - boundary, boundary - end, 0) for boundary in boundaries)
    return dict(
        word_boundary_distance_s=midpoint_distance,
        interval_boundary_distance_s=interval_distance,
        voiced_subtype="near_word_boundary" if midpoint_distance <= 0.1 + 1e-9 else "other",
    )
