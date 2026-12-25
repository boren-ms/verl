"""Timing-only segment-granularity upper bounds; transcripts remain separate."""

import collections
import math
import re
from bisect import bisect_left, bisect_right
from functools import lru_cache

FA_DEFINITION = "hypothesis-boundaries-v1"


def union_intervals(intervals, gap=0.0):
    merged = []
    for start, end in sorted(intervals):
        if not math.isfinite(start + end) or end <= start:
            raise ValueError("Invalid activity interval")
        if merged and start - merged[-1][1] <= gap + 1e-9:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def oracle_pieces(start, end, reference, min_gap=0.2):
    activity = union_intervals([(item["start"], item["end"]) for item in reference], min_gap - 1e-8)
    pieces = [(max(start, left), min(end, right)) for left, right in activity if max(start, left) < min(end, right)]
    return pieces


def reference_statistics(reference):
    speakers = collections.defaultdict(list)
    for item in reference:
        speakers[item["speaker"]].append((item["start"], item["end"]))
    gaps = []
    lengths = []
    for intervals in speakers.values():
        merged = union_intervals(intervals)
        lengths.extend(end - start for start, end in merged)
        gaps.extend(right[0] - left[1] for left, right in zip(merged, merged[1:], strict=False))
    return gaps, lengths


def fa_breakdown(reference, hypothesis, duration):
    reference_activity = union_intervals(
        [
            (max(0.0, item["start"]), min(duration, item["end"]))
            for item in reference
            if min(duration, item["end"]) > max(0.0, item["start"])
        ]
    )
    reference_starts = [start for start, end in reference_activity]
    reference_ends = [end for start, end in reference_activity]
    interiors = []
    for segment in hypothesis:
        start, end = max(0.0, segment["start"]), min(duration, segment["end"])
        first = bisect_right(reference_ends, start)
        last = bisect_left(reference_starts, end) - 1
        if end > start and first <= last:
            interiors.append(
                dict(
                    start=max(start, reference_starts[first]),
                    end=min(end, reference_ends[last]),
                    speaker=segment["speaker"],
                )
            )
    events = collections.defaultdict(list)
    for category, segments in enumerate((reference, hypothesis, interiors)):
        for item in segments:
            start = max(0.0, item["start"])
            end = min(duration, item["end"])
            if end > start:
                events[start].append((category, item["speaker"], 1))
                events[end].append((category, item["speaker"], -1))
    active = [collections.Counter() for _ in range(3)]
    totals = dict(interior=0.0, edge=0.0, other=0.0, miss=0.0, reference=0.0)
    previous = 0.0
    for timestamp, changes in sorted(events.items()):
        width = timestamp - previous
        ref_count, hyp_count, interior_count = [sum(count > 0 for count in group.values()) for group in active]
        false_alarm = width * max(0, hyp_count - ref_count)
        if ref_count:
            totals["other"] += false_alarm
        else:
            totals["interior"] += width * interior_count
            totals["edge"] += width * (hyp_count - interior_count)
        totals["miss"] += width * max(0, ref_count - hyp_count)
        totals["reference"] += width * ref_count
        for category_index, speaker, delta in changes:
            active[category_index][speaker] += delta
        previous = timestamp
    return totals


def transcript_stream(segments):
    texts = collections.defaultdict(list)
    for segment in segments:
        texts[segment["speaker"]].append(segment.get("text", ""))
    return dict(texts)


def normalized_uroman(text, romanizer):
    romanized = romanizer.romanize_string(text).lower().replace("’", "'")
    return re.sub(" +", " ", re.sub("([^a-z' ])", " ", romanized)).strip()


@lru_cache(maxsize=16384)
def romanizable_letter(character, romanizer):
    return bool(normalized_uroman(character, romanizer))


def uroman_coverage(text, romanizer):
    letters = [character for character in text if character.isalpha()]
    covered = sum(romanizable_letter(character, romanizer) for character in letters)
    return dict(letters=len(letters), covered_letters=covered)


def checked_pieces(segment, pieces):
    previous = segment["start"]
    output = []
    for start, end in pieces:
        if not math.isfinite(start + end) or start < previous - 1e-8 or end <= start:
            raise ValueError("Invalid or overlapping postprocessed activity")
        if start < segment["start"] - 1e-8 or end > segment["end"] + 1e-8:
            raise ValueError("Postprocessed activity extends beyond original segment")
        output.append(dict(start=start, end=end, speaker=segment["speaker"]))
        previous = end
    return output


def rates(counts):
    denominator = counts["reference"]
    if denominator <= 0:
        raise ValueError("Nonpositive reference denominator")
    result = {key: 100 * counts[key] / denominator for key in ("miss", "FA", "conf")}
    result["DER"] = sum(result.values())
    return result
