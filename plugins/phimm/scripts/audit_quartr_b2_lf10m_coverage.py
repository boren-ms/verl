#!/usr/bin/env python3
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
"""Explain duration and transcript coverage from the saved Second33 audit inputs."""

import argparse
import csv
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from prepare_quartr_b2_2nd33_lf10m import BATCHES, grams, grouped, pressure_guard
from prepare_quartr_fy27_lf10m import TIMESTAMP, save_json, unpack_record


def merged(intervals):
    result = []
    for start, end in sorted(intervals):
        assert end > start
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return result


def interval_frames(intervals):
    return sum(end - start for start, end in merged(intervals))


def intersection_frames(first, second):
    total = 0
    first = merged(first)
    second = merged(second)
    first_index = second_index = 0
    while first_index < len(first) and second_index < len(second):
        first_start, first_end = first[first_index]
        second_start, second_end = second[second_index]
        total += max(0, min(first_end, second_end) - max(first_start, second_start))
        if first_end <= second_end:
            first_index += 1
        else:
            second_index += 1
    return total


def timestamp_coverage(row):
    import blobfile as bf

    uri = row["audio_path"].split("!")[0].removesuffix(".audio") + ".transcription"
    with bf.BlobFile(uri, "rb") as handle:
        text = unpack_record(handle.read(), "transcription")[0].decode("utf-8-sig")
    intervals = []
    for line in text.splitlines():
        match = TIMESTAMP.match(line)
        if match:
            start, end = float(match[1]), float(match[2])
            assert 0 <= start < end <= row["audio_length"] + 0.011
            intervals.append((round(start * 16000), round(min(end, row["audio_length"]) * 16000)))
    return interval_frames(intervals) / 16000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    args = parser.parse_args()
    assert os.getpriority(os.PRIO_PROCESS, 0) == 19
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    pressure_guard()
    root = args.input_dir
    short = grouped([json.loads(line) for line in (root / "short.jsonl").read_text().splitlines()])
    short_table = list(csv.DictReader((root / "short.tsv").open(), delimiter="\t"))
    short_intervals = defaultdict(list)
    edited_events = set()
    for row in short_table:
        event = row["Event_ID"]
        if row["Audio_Edit"]:
            edited_events.add(event)
            continue
        clock = str(int(row["Source_Chunk_Index"] or "0"))
        start = round(float(row["Start_Seconds"]) * 16000) + int(row["Part_Start_Frame"])
        frames = int(row["Part_End_Frame"]) - int(row["Part_Start_Frame"])
        assert abs(frames / 16000 - float(row["Duration_Seconds"])) < 1 / 16000
        short_intervals[event, clock].append((start, start + frames))
    results = []
    for subset in BATCHES:
        events = grouped([json.loads(line) for line in (root / (subset + ".jsonl")).read_text().splitlines()])
        table = list(csv.DictReader((root / (subset + ".tsv")).open(), delimiter="\t"))
        for event, rows in events.items():
            if event not in short:
                continue
            pressure_guard()
            target_grams = set().union(*(grams(row["text"]) for row in rows))
            source_grams = set().union(*(grams(row["text"]) for row in short[event]))
            shared = source_grams & target_grams
            snippets = []
            text = " ".join(row["text"] for row in sorted(rows, key=lambda row: row["chunk_index"]))
            for pattern in (
                r"(?:quarter|fiscal|full.year|half.year|first.half|FY|202[0-9]|investor|capital markets).{0,80}",
            ):
                snippets.extend(match.group() for match in list(re.finditer(pattern, text, flags=re.IGNORECASE))[:8])
            result = {
                "event_id": event,
                "subset": subset,
                "segment_local_8gram_short_coverage": len(shared) / max(len(source_grams), 1),
                "segment_local_8gram_long_coverage": len(shared) / max(len(target_grams), 1),
                "shared_8grams": len(shared),
                "short_8grams": len(source_grams),
                "long_8grams": len(target_grams),
                "title_contexts": snippets,
                "short_intro": " ".join(row["text"] for row in short[event])[:4000],
                "long_intro": text[:4000],
            }
            if subset == "nofl":
                assert event not in edited_events, "NOFL时间轴含手工剪辑，需要audio_cut_mapping才能比较"
                long_intervals = defaultdict(list)
                for row in table:
                    if row["Event_ID"] == event:
                        clock = str(int(row["Source_Chunk_Index"] or "0"))
                        long_intervals[clock].append((int(row["Source_Start_Frame"]), int(row["Source_End_Frame"])))
                clocks = set(long_intervals) | {clock for parent, clock in short_intervals if parent == event}
                short_frames = long_frames = overlap_frames = 0
                for clock in clocks:
                    source = short_intervals[event, clock]
                    target = long_intervals[clock]
                    short_frames += interval_frames(source)
                    long_frames += interval_frames(target)
                    overlap_frames += intersection_frames(source, target)
                long_sum = sum(row["audio_length"] for row in rows)
                assert abs(long_sum - long_frames / 16000) < 0.0001
                result["nofl_source_timeline"] = {
                    "clocks": sorted(clocks),
                    "long_union_seconds": long_frames / 16000,
                    "short_delivered_union_seconds": short_frames / 16000,
                    "intersection_seconds": overlap_frames / 16000,
                    "long_only_seconds": (long_frames - overlap_frames) / 16000,
                    "short_only_seconds": (short_frames - overlap_frames) / 16000,
                }
            else:
                result["timeline_caveat_zh"] = (
                    "FL长块经源方FL重组，不能把其Source_Start_Frame直接当作短版原始音频坐标。"
                )
                with ThreadPoolExecutor(max_workers=4) as executor:
                    annotated = sum(executor.map(timestamp_coverage, rows))
                result["fl_timestamp_coverage"] = {
                    "long_annotated_union_seconds": annotated,
                    "long_outside_annotated_intervals_seconds": sum(row["audio_length"] for row in rows) - annotated,
                    "caveat_zh": "未覆盖区间指未落入交付转写时间戳，不等同于静音或已验证的非英语。",
                }
            results.append(result)
            print(
                event,
                subset,
                "段内8-gram覆盖",
                result["segment_local_8gram_short_coverage"],
                result.get("nofl_source_timeline"),
                flush=True,
            )
    save_json(
        root / "coverage-audit.json",
        {
            "line_zh": "研究线",
            "method_zh": (
                "逐原始短段及长chunk分别取8-gram集合，不引入段间拼接虚构n-gram；"
                "NOFL按源音频/Source_Chunk_Index逐帧合并坐标比较覆盖，FL重组时钟不直接比较。"
            ),
            "events": results,
        },
    )


if __name__ == "__main__":
    main()
