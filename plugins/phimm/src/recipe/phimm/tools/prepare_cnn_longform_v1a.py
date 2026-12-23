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
"""Regroup audited CNN parents into aligned, roughly thirty-second decode segments."""

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

RATE = 16000
DESTINATION = "az://orngwus2cresco/data/boren/data/diarization/cnn_speakerid/longform_v1a"
EXTRA_KEYS = [
    "id",
    "language",
    "audio_path",
    "parent_audio_path",
    "episode_id",
    "n_segments",
    "seg_start",
    "seg_end",
    "reference_scope",
    "segment_reference_texts",
    "speaker",
    "speaker_names",
    "audio_length",
    "total_audio_length",
    "speaker_switches",
    "cue_indices",
    "cue_breakpoints_json",
    "source_utt_ids",
    "source_start_ms",
    "source_end_ms",
    "segment_provenance_json",
    "chunking_method",
]


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def source_digest(utterance):
    return hashlib.sha256(
        encoded({key: value for key, value in utterance.items() if key != "speaker"}).encode()
    ).hexdigest()


def read_rows(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def source_utterances(parent):
    keys = (
        "audio_path",
        "segment_reference_texts",
        "audio_length",
        "speaker",
        "source_utt_ids",
        "cue_indices",
        "source_start_ms",
        "source_end_ms",
    )
    for values in zip(*(parent[key] for key in keys), strict=True):
        path, text, duration, speaker, identifier, cue, start, end = values
        yield dict(
            audio_path=path,
            text=text,
            audio_length=duration,
            speaker=speaker,
            utt_id=identifier,
            cue=cue,
            start_ms=start,
            end_ms=end,
            episode_id=parent["episode_id"],
        )


def gt90_rows(input_dir):
    path = Path(input_dir) / "_excluded/utterances.jsonl"
    if path.exists():
        for row in read_rows(path):
            if row["audio_length"] <= 90:
                raise ValueError("Expected historical gt90 source list")
            yield row


def gt90_sources(input_dir):
    keys = ("audio_path", "text", "audio_length", "utt_id", "cue", "start_ms", "end_ms", "episode_id")
    for row in gt90_rows(input_dir):
        yield dict({key: row[key] for key in keys}, speaker="1", audio_length=round(row["audio_length"] * RATE) / RATE)


def additional_windows(row):
    """Keep every surviving gt90 slice; preserve a final window shorter than 60 s."""
    groups, pending, frames = [], [], 0
    for index, duration in enumerate(row["audio_length"]):
        value = round(duration * RATE)
        if pending and frames + value > 90 * RATE:
            groups.append(pending)
            pending, frames = [], 0
        pending.append(index)
        frames += value
        if frames >= 60 * RATE:
            groups.append(pending)
            pending, frames = [], 0
    if pending:
        groups.append(pending)
    arrays = (
        "audio_path",
        "segment_reference_texts",
        "speaker",
        "audio_length",
        "cue_indices",
        "source_utt_ids",
        "source_start_ms",
        "source_end_ms",
        "segment_provenance_json",
    )
    cue = row["cue_indices"][0][0]
    for index, indices in enumerate(groups):
        result = dict(row)
        result.update({key: [row[key][point] for point in indices] for key in arrays})
        identifier = f"{row['episode_id']}/gt90_cue{cue:06d}/window{index:06d}"
        result.update(
            id=f"cnn_chunk60_90:{identifier}",
            parent_audio_path=identifier,
            n_segments=len(indices),
            total_audio_length=sum(result["audio_length"]),
            seg_end=sum(result["audio_length"]),
            text=" ".join(result["segment_reference_texts"]),
            speaker_switches=0,
        )
        yield result


def release_parents(input_dir, kind, alignments, max_segment_wpm, min_aligned_split_wpm, include_gt90):
    from recipe.phimm.tools.prepare_cnn_longform import sample

    additions = defaultdict(list)
    if include_gt90:
        for row in gt90_rows(input_dir):
            additions[row["episode_id"]].append(row)
    gaps = {}
    gap_path = Path(input_dir) / "episode_audit.jsonl"
    if additions and gap_path.exists():
        gaps = {row["episode_id"]: row["source_missing_cue_ranges"] for row in read_rows(gap_path)}
    for parent in read_rows(Path(input_dir) / kind / "en.jsonl"):
        if kind == "session" and (extra := additions.pop(parent["episode_id"], [])):
            originals = [
                dict(unit, speaker_name=parent["speaker_names"][int(unit["speaker"]) - 1])
                for unit in source_utterances(parent)
            ]
            combined = sorted(originals + extra, key=lambda unit: unit["cue"])
            if len({unit["utt_id"] for unit in combined}) != len(combined):
                raise ValueError("Duplicate restored gt90 source")
            parent = sample(combined, "session", 0, gaps.get(parent["episode_id"], []))
        yield dict(parent, _from_v1=True)
    if kind == "session":
        for episode in sorted(additions):
            yield sample(sorted(additions[episode], key=lambda unit: unit["cue"]), "session", 0, gaps.get(episode, []))
    else:
        for episode in sorted(additions):
            for source in sorted(additions[episode], key=lambda unit: unit["cue"]):
                parent = sample([source], "session", 0, [])
                removed = []
                row, excluded = regroup(parent, alignments, max_segment_wpm, min_aligned_split_wpm, removed)
                windows = list(additional_windows(row)) if row is not None else [None]
                for index, window in enumerate(windows):
                    # Source accounting occurs once, even when it produces several windows.
                    yield dict(
                        parent,
                        _prepared=(window, excluded if index == 0 else [], removed if index == 0 else []),
                        _input_frames=round(source["audio_length"] * RATE) if index == 0 else 0,
                        _audit_source=index == 0,
                        _gt90_additional=True,
                    )


def candidates(input_dir, output):
    count = boundary = 0
    frames = 0
    with Path(output).open("w") as stream:
        for parent in read_rows(Path(input_dir) / "session/en.jsonl"):
            for utterance in source_utterances(parent):
                duration = utterance["audio_length"]
                if 40 < duration <= 90:
                    stream.write(encoded(utterance) + "\n")
                    count += 1
                    boundary += duration < 45
                    frames += round(duration * RATE)
        for utterance in gt90_sources(input_dir):
            if utterance["audio_length"] <= 300:
                stream.write(encoded(utterance) + "\n")
                count += 1
                frames += round(utterance["audio_length"] * RATE)
    return {"utterances": count, "audio_seconds": frames / RATE, "round_boundary_40_45_utterances": boundary}


def split_frames(duration):
    frames = round(duration * RATE)
    count = max(2, round(duration / 30))
    return [round(index * frames / count) for index in range(count + 1)]


def assign_words(text, word_spans, unit_counts, boundaries, max_segment_wpm=None, allow_empty=False):
    words = text.split()
    if len(unit_counts) != len(words) or sum(unit_counts) != len(word_spans):
        raise ValueError("alignment_token_mapping_mismatch")
    duration = boundaries[-1] / RATE
    previous = 0.0
    for span in word_spans:
        start, end = span["start"], span["end"]
        if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start <= end <= duration + 0.02:
            raise ValueError("alignment_invalid_word_interval")
        if start < previous - 0.02:
            raise ValueError("alignment_nonmonotonic_intervals")
        previous = end
    midpoints, offset = [], 0
    for count in unit_counts:
        midpoints.append((word_spans[offset]["start"] + word_spans[offset + count - 1]["end"]) / 2 if count else None)
        offset += count
    if not any(point is not None for point in midpoints):
        raise ValueError("alignment_no_words")
    for index, point in enumerate(midpoints):
        if point is None:
            midpoints[index] = next((value for value in reversed(midpoints[:index]) if value is not None), None)
            if midpoints[index] is None:
                midpoints[index] = next(value for value in midpoints[index + 1 :] if value is not None)
    buckets = [[] for _ in boundaries[:-1]]
    for word, point in zip(words, midpoints, strict=True):
        segment = next((index for index, end in enumerate(boundaries[1:]) if point * RATE < end), len(buckets) - 1)
        buckets[segment].append(word)
    if not allow_empty and any(not bucket for bucket in buckets):
        raise ValueError("alignment_empty_segment")
    if max_segment_wpm is not None and any(
        len(bucket) * 60 / ((end - start) / RATE) > max_segment_wpm
        for bucket, start, end in zip(buckets, boundaries, boundaries[1:], strict=False)
    ):
        raise ValueError("alignment_segment_above_max_wpm")
    texts = [" ".join(bucket) for bucket in buckets]
    if " ".join(text for text in texts if text) != " ".join(words):
        raise ValueError("alignment_word_order_changed")
    return texts


def selector(frame):
    seconds = frame / RATE
    if int(seconds * RATE) < frame:
        seconds = math.nextafter(seconds, math.inf)
    return repr(seconds)


def parts(utterance, alignment, max_segment_wpm=None):
    duration = utterance["audio_length"]
    total = round(duration * RATE)
    if duration <= 40:
        boundaries, texts = [0, total], [utterance["text"]]
    else:
        if duration > 300:
            raise ValueError("alignment_over_aligner_limit")
        if alignment is None:
            raise ValueError("alignment_missing")
        if alignment.get("error"):
            raise ValueError(alignment["error"])
        if alignment.get("source_sha256") != source_digest(utterance):
            raise ValueError("alignment_source_mismatch")
        boundaries = split_frames(duration)
        texts = assign_words(
            utterance["text"],
            alignment["words"],
            alignment["unit_counts"],
            boundaries,
            max_segment_wpm,
            allow_empty=duration > 90,
        )
    result = []
    for text, start, end in zip(texts, boundaries, boundaries[1:], strict=False):
        path = utterance["audio_path"]
        if len(texts) > 1:
            path += f"#{selector(start)}:{selector(end)}"
        result.append(
            dict(
                utterance,
                audio_path=path,
                text=text,
                frames=end - start,
                source_offset_start=start / RATE,
                source_offset_end=end / RATE,
                split_origin=len(texts) > 1,
            )
        )
    return result


def regroup_run(units):
    segments, pending, duration = [], [], 0
    for unit in units:
        if pending and duration + unit["frames"] > 40 * RATE:
            segments.append(pending)
            pending, duration = [], 0
        pending.append(unit)
        duration += unit["frames"]
    if pending:
        if duration < 20 * RATE and segments and sum(unit["frames"] for unit in segments[-1]) + duration <= 45 * RATE:
            segments[-1].extend(pending)
        else:
            segments.append(pending)
    return segments


def regroup(parent, alignments, max_segment_wpm=None, min_aligned_split_wpm=None, excluded_slices=None):
    if excluded_slices is None:
        excluded_slices = []
    exclusion_breaks = {
        point["before_cue"]
        for value in parent["cue_breakpoints_json"]
        if (point := json.loads(value))["omitted_cue_count"] > point["source_missing_cue_count"]
    }
    segments, pending, excluded, breaks = [], [], [], list(parent["cue_breakpoints_json"])
    for utterance in source_utterances(parent):
        if utterance["cue"] in exclusion_breaks:
            segments.extend(regroup_run(pending))
            pending = []
        try:
            units = parts(utterance, alignments.get(utterance["utt_id"]), max_segment_wpm)
        except ValueError as error:
            segments.extend(regroup_run(pending))
            pending = []
            excluded.append(dict(utterance, reason=str(error)))
            breaks.append(
                encoded(dict(excluded_utt_id=utterance["utt_id"], excluded_cue=utterance["cue"], reason=str(error)))
            )
            continue
        for unit in units:
            word_rate = len(unit["text"].split()) * 60 * RATE / unit["frames"]
            empty_gt90 = utterance["audio_length"] > 90 and not unit["text"]
            if empty_gt90 or (
                unit["split_origin"] and min_aligned_split_wpm is not None and word_rate < min_aligned_split_wpm
            ):
                excluded_slices.append(
                    dict(
                        utt_id=unit["utt_id"],
                        episode_id=unit["episode_id"],
                        parent_id=parent["id"],
                        audio_path=unit["audio_path"],
                        source_offset_start=unit["source_offset_start"],
                        source_offset_end=unit["source_offset_end"],
                        audio_length=unit["frames"] / RATE,
                        text=unit["text"],
                        words_per_minute=word_rate,
                        reason=(
                            "gt90s_empty_slice"
                            if empty_gt90
                            else "gt90s_low_wpm_slice"
                            if utterance["audio_length"] > 90
                            else "aligned_split_below_min_wpm"
                        ),
                        minimum_words_per_minute=min_aligned_split_wpm,
                    )
                )
            else:
                pending.append(unit)
    segments.extend(regroup_run(pending))
    if not segments:
        return None, excluded
    labels = list(dict.fromkeys(unit["speaker"] for segment in segments for unit in segment))
    mapping = {label: str(index + 1) for index, label in enumerate(labels)}
    row = {key: parent[key] for key in ("id", "language", "episode_id", "parent_audio_path")}
    references = [" ".join(unit["text"] for unit in segment) for segment in segments]
    durations = [sum(unit["frames"] for unit in segment) / RATE for segment in segments]
    provenance = []
    for segment in segments:
        offset, entries = 0, []
        for unit in segment:
            entries.append(
                dict(
                    speaker=mapping[unit["speaker"]],
                    start=offset / RATE,
                    end=(offset + unit["frames"]) / RATE,
                    audio_length=unit["frames"] / RATE,
                    source_utt_id=unit["utt_id"],
                    source_start_ms=unit["start_ms"],
                    source_end_ms=unit["end_ms"],
                    source_offset_start=unit["source_offset_start"],
                    source_offset_end=unit["source_offset_end"],
                    split_origin=unit["split_origin"],
                )
            )
            offset += unit["frames"]
        provenance.append(encoded(entries))
    speakers = [mapping[unit["speaker"]] for segment in segments for unit in segment]
    row.update(
        audio_path=[";".join(unit["audio_path"] for unit in segment) for segment in segments],
        segment_reference_texts=references,
        text=" ".join(references),
        n_segments=len(segments),
        reference_scope="parent",
        seg_start=0.0,
        seg_end=sum(durations),
        speaker=[[mapping[unit["speaker"]] for unit in segment] for segment in segments],
        speaker_names=[parent["speaker_names"][int(label) - 1] for label in labels],
        audio_length=durations,
        total_audio_length=sum(durations),
        speaker_switches=sum(left != right for left, right in itertools.pairwise(speakers)),
        cue_indices=[[unit["cue"] for unit in segment] for segment in segments],
        cue_breakpoints_json=breaks,
        source_utt_ids=[[unit["utt_id"] for unit in segment] for segment in segments],
        source_start_ms=[[unit["start_ms"] for unit in segment] for segment in segments],
        source_end_ms=[[unit["end_ms"] for unit in segment] for segment in segments],
        segment_provenance_json=provenance,
        chunking_method="cnn_greedy40_aligned_equal30_v1a",
    )
    return row, excluded


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        return {"count": 0}
    return dict(
        count=len(ordered),
        min=ordered[0],
        max=ordered[-1],
        **{
            f"p{percentile}": ordered[math.floor((len(ordered) - 1) * percentile / 100)]
            for percentile in (1, 5, 50, 90, 95, 99)
        },
    )


def word_rate_summary(
    values, max_segment_wpm=None, min_aligned_split_wpm=None, statistics_stage="final_regrouped_segments"
):
    return dict(
        words_per_minute=distribution(values),
        below60_segments=sum(value < 60 for value in values),
        above300_segments=sum(value > 300 for value in values),
        filtering_enabled=max_segment_wpm is not None or min_aligned_split_wpm is not None,
        minimum_aligned_split_filtering_enabled=min_aligned_split_wpm is not None,
        maximum_alignment_segment_filtering_enabled=max_segment_wpm is not None,
        statistics_stage=statistics_stage,
        definition="len(original_reference.split())*60/audio_length；默认仅审计，过滤状态单独记录",
    )


def validation_source(kind, uri):
    return [
        {
            "dataset_name": "jsonl",
            "jsonl_block_size": 67108864,
            "val_batch_size": -1,
            "jsonl_paths": uri,
            "add_task_info": {"style": "verb", "language": "English", "lang_hint": True},
            "post_process": {
                "add_field": {"fields": {"data_source": f"cnn_{kind}_v1a"}},
                "verl_format": {"prompt_key": "prompt", "extra_keys": EXTRA_KEYS},
            },
        }
    ]


def prepare(
    input_dir,
    alignment_file,
    output_dir,
    base_commit,
    sample_limit=-1,
    max_segment_wpm=None,
    min_aligned_split_wpm=None,
    release_status="v1a-provisional",
):
    import yaml

    root = Path(output_dir)
    root.mkdir(exist_ok=False, parents=True)
    alignments = {}
    for path in (
        sorted(Path(alignment_file).glob("*.jsonl")) if Path(alignment_file).is_dir() else [Path(alignment_file)]
    ):
        for row in read_rows(path):
            if row["utt_id"] in alignments:
                raise ValueError("Duplicate alignment result")
            alignments[row["utt_id"]] = row
    audit = dict(
        line="研究线",
        release_status=release_status,
        usage=f"研究线；正式版 {release_status}" if release_status in ("v1a", "v1a.1") else "临时版，不用于训练",
        base_commit=base_commit,
        updated_pst=datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(),
        input_dir=str(input_dir),
        alignment_results=len(alignments),
        split_boundary_rule="n=max(2,round(d/30))，整数帧等分",
        reference_scope="parent",
        context_aware_enable=False,
        alignment_max_segment_wpm=max_segment_wpm,
        minimum_aligned_split_wpm=min_aligned_split_wpm,
        low_wpm_slice_policy="仅删不合格对齐切片，保留其余切片；删片缺口不硬断，非切分句不筛词速",
        audio_storage="原chunk spec与#start:end、;组合，不物化音频",
        datasets={},
    )
    include_gt90 = release_status == "v1a.1"
    gt90_identifiers = {row["utt_id"] for row in gt90_rows(input_dir)} if include_gt90 else set()
    audit["gt90_policy"] = (
        "90<d<=300整句对齐后逐片删空片和低词速片；d>300暂不跑；原chunk窗口不动，另建gt90窗口并保留尾窗"
        if include_gt90
        else "历史v1排除"
    )
    for kind in ("session", "chunk60_90"):
        directory = root / kind
        directory.mkdir()
        counters, speaker_histogram, reasons, durations = Counter(), Counter(), Counter(), []
        excluded_frames = excluded_slice_frames = input_frames = 0
        parent_durations = []
        word_rates, aligned_split_word_rates = [], []
        digest = hashlib.sha256()
        example_rows, example_gt90 = [], None
        removed_low_frames = removed_empty_frames = 0
        with (
            (directory / "en.jsonl").open("w") as manifest,
            (directory / "examples.jsonl").open("w") as examples,
            (directory / "excluded_alignment.jsonl").open("w") as excluded_stream,
            (directory / "excluded_low_wpm_slices.jsonl").open("w") as excluded_slice_stream,
            (directory / "excluded_gt90_empty_slices.jsonl").open("w") as empty_slice_stream,
        ):
            parents = release_parents(input_dir, kind, alignments, max_segment_wpm, min_aligned_split_wpm, include_gt90)
            for index, parent in enumerate(parents):
                if 0 <= sample_limit <= index:
                    break
                input_frames += parent.get(
                    "_input_frames", sum(round(duration * RATE) for duration in parent["audio_length"])
                )
                if "_prepared" in parent:
                    row, excluded, excluded_slices = parent["_prepared"]
                else:
                    excluded_slices = []
                    row, excluded = regroup(parent, alignments, max_segment_wpm, min_aligned_split_wpm, excluded_slices)
                for unit in excluded_slices:
                    empty = unit["reason"] == "gt90s_empty_slice"
                    (empty_slice_stream if empty else excluded_slice_stream).write(encoded(unit) + "\n")
                    counters["excluded_gt90_empty_slices" if empty else "excluded_low_wpm_slices"] += 1
                    excluded_slice_frames += round(unit["audio_length"] * RATE)
                    if empty:
                        removed_empty_frames += round(unit["audio_length"] * RATE)
                    else:
                        removed_low_frames += round(unit["audio_length"] * RATE)
                    if unit["utt_id"] in gt90_identifiers:
                        counters[unit["reason"]] += 1
                        counters[unit["reason"] + "_frames"] += round(unit["audio_length"] * RATE)
                counters["input_samples"] += 1
                counters["source_v1_samples"] += bool(parent.get("_from_v1"))
                for utterance in excluded:
                    excluded_stream.write(encoded(utterance) + "\n")
                    counters["excluded_alignment_utterances"] += 1
                    reasons[utterance["reason"]] += 1
                    excluded_frames += round(utterance["audio_length"] * RATE)
                excluded_ids = {utterance["utt_id"] for utterance in excluded}
                for utterance in source_utterances(parent):
                    if not parent.get("_audit_source", True):
                        continue
                    if utterance["utt_id"] in gt90_identifiers:
                        counters["gt90_input_utterances"] += 1
                        counters["gt90_input_frames"] += round(utterance["audio_length"] * RATE)
                        if utterance["utt_id"] in excluded_ids:
                            counters["gt90_whole_excluded_utterances"] += 1
                            counters["gt90_whole_excluded_frames"] += round(utterance["audio_length"] * RATE)
                    if utterance["audio_length"] > 40 and utterance["utt_id"] not in excluded_ids:
                        for unit in parts(utterance, alignments.get(utterance["utt_id"]), max_segment_wpm):
                            aligned_split_word_rates.append(len(unit["text"].split()) * 60 * RATE / unit["frames"])
                if row is None:
                    counters["empty_samples"] += 1
                    continue
                raw = encoded(row) + "\n"
                manifest.write(raw)
                digest.update(raw.encode())
                if len(example_rows) < 2:
                    example_rows.append(raw)
                if example_gt90 is None and any(
                    identifier in gt90_identifiers for segment in row["source_utt_ids"] for identifier in segment
                ):
                    example_gt90 = raw
                counters["samples"] += 1
                if parent.get("_gt90_additional"):
                    counters["gt90_additional_windows"] += 1
                    counters["gt90_additional_window_frames"] += round(row["total_audio_length"] * RATE)
                parent_durations.append(row["total_audio_length"])
                counters["samples_below60"] += row["total_audio_length"] < 60
                counters["samples_below20"] += row["total_audio_length"] < 20
                counters["speaker_switches"] += row["speaker_switches"]
                speaker_histogram[len(row["speaker_names"])] += 1
                durations.extend(row["audio_length"])
                word_rates.extend(
                    len(text.split()) * 60 / duration
                    for text, duration in zip(row["segment_reference_texts"], row["audio_length"], strict=True)
                )
                for duration, metadata in zip(row["audio_length"], row["segment_provenance_json"], strict=True):
                    entries = json.loads(metadata)
                    for entry in entries:
                        if entry["source_utt_id"] in gt90_identifiers:
                            counters["gt90_retained_slices"] += 1
                            counters["gt90_retained_frames"] += round(entry["audio_length"] * RATE)
                    counters["segments_from_merge"] += len(entries) > 1
                    counters["segments_from_split"] += any(entry["split_origin"] for entry in entries)
                    counters["segments_cross_speaker"] += len({entry["speaker"] for entry in entries}) > 1
                    counters["segments_below20"] += duration < 20
                    counters["segments_above40_tail_merge"] += duration > 40
                    counters["audio_frames"] += round(duration * RATE)
            if example_gt90 is not None and example_gt90 not in example_rows:
                example_rows = example_rows[:1] + [example_gt90]
            examples.writelines(example_rows)
            assert counters["samples"] + counters["empty_samples"] == counters["input_samples"]
            assert counters["audio_frames"] + excluded_frames + excluded_slice_frames == input_frames
        summary = dict(
            counters,
            audio_seconds=counters["audio_frames"] / RATE,
            segments=len(durations),
            input_audio_seconds=input_frames / RATE,
            duration_conservation_passed=True,
            sample_duration_seconds=distribution(parent_durations),
            excluded_alignment_audio_seconds=excluded_frames / RATE,
            excluded_low_wpm_slice_audio_seconds=removed_low_frames / RATE,
            excluded_gt90_empty_slice_audio_seconds=removed_empty_frames / RATE,
            excluded_alignment_reasons=dict(reasons),
            segment_duration_seconds=distribution(durations),
            segment_word_rate_audit=word_rate_summary(word_rates, max_segment_wpm, min_aligned_split_wpm),
            aligned_split_word_rate_audit=word_rate_summary(
                aligned_split_word_rates, max_segment_wpm, min_aligned_split_wpm, "before_minimum_aligned_split_filter"
            ),
            speakers_per_sample=dict(speaker_histogram),
            cross_speaker_segment_fraction=counters["segments_cross_speaker"] / len(durations) if durations else 0,
            sha256=digest.hexdigest(),
        )
        audit["datasets"][kind] = summary
        (directory / "audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        (directory / "data.yaml").write_text(
            yaml.safe_dump(
                validation_source(kind, f"{DESTINATION}/{kind}/en.jsonl"), allow_unicode=True, sort_keys=False
            )
        )
        (directory / "data_local.yaml").write_text(
            yaml.safe_dump(
                validation_source(kind, str((directory / "en.jsonl").resolve())), allow_unicode=True, sort_keys=False
            )
        )
    (root / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--alignments")
    parser.add_argument("--base-commit")
    parser.add_argument("--candidates")
    parser.add_argument("--sample-limit", type=int, default=-1)
    parser.add_argument("--max-segment-wpm", type=float)
    parser.add_argument("--min-aligned-split-wpm", type=float)
    parser.add_argument("--release-status", choices=("v1a-provisional", "v1a", "v1a.1"), default="v1a-provisional")
    args = parser.parse_args()
    if args.candidates:
        print(encoded(candidates(args.input_dir, args.candidates)))
    else:
        if not all((args.output_dir, args.alignments, args.base_commit)):
            parser.error("--output-dir, --alignments and --base-commit are required for preparation")
        print(
            encoded(
                prepare(
                    args.input_dir,
                    args.alignments,
                    args.output_dir,
                    args.base_commit,
                    args.sample_limit,
                    args.max_segment_wpm,
                    args.min_aligned_split_wpm,
                    args.release_status,
                )
            )
        )


if __name__ == "__main__":
    main()
