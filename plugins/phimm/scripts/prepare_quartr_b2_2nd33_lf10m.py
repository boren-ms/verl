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
"""Audit Second33 against delivered Batch2 long audio and extract unchanged rows."""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import time
import types
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from prepare_quartr_fy27_lf10m import datasource, save_json, save_jsonl, source_frames, unpack_record

ORANGE = "az://orngwus2cresco/data/"
LONG_ROOT = ORANGE + "boren/data/Training/quartr_fy27_lf10m_20261215_v1/"
SHORT_ROOT = ORANGE + "speech/users/qimiao/EarningsCall_Quartr_FY27_Batch2_Parital_Second33/"
SHORT_MANIFEST = ORANGE + "boren/data/Training/quartr_b2_2nd33_split_20261215_v1/quartr_b2_2nd33_org.jsonl"
NAME = "quartr_b2_2nd33_lf10m"
BATCHES = {"nofl": "quartr_fy27_b2_lf10m_nofl96", "fl": "quartr_fy27_b2_lf10m_fl11"}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def grams(text):
    words = re.findall(r"[a-z0-9]+", re.sub(r"<[^>]+>", " ", text).lower())
    return set(zip(*(words[index:] for index in range(8)), strict=False))


def grouped(rows):
    result = defaultdict(list)
    for row in rows:
        result[str(row["event_id"])].append(row)
    return result


def pressure_guard():
    available = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
    assert available > 64 * 1024 * 1024, "可用内存不足64 GiB，停止以免影响训练"
    for resource, limit in (("io", 5), ("memory", 1)):
        pressure = float(re.search(r"some avg10=([\d.]+)", Path(f"/proc/pressure/{resource}").read_text())[1])
        assert pressure < limit, f"{resource} 压力过高，停止以免影响训练"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--publish-root", required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    assert not args.publish or args.prepare
    assert os.getpriority(os.PRIO_PROCESS, 0) == 19
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert os.environ.get(variable) == "1", variable
    assert args.publish_root.startswith(ORANGE + "boren/data/Training/")
    pressure_guard()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    import blobfile as bf

    inputs = []

    def read(uri, filename):
        with bf.BlobFile(uri, "rb") as handle:
            data = handle.read()
        (args.output_dir / filename).write_bytes(data)
        inputs.append({"uri": uri, "file": filename, "bytes": len(data), "sha256": sha256(data)})
        return data

    started = time.monotonic()
    short_rows = [json.loads(line) for line in read(SHORT_MANIFEST, "short.jsonl").splitlines()]
    short_events = grouped(short_rows)
    assert len(short_events) == 33
    delivery = list(
        csv.DictReader(
            io.StringIO(read(SHORT_ROOT + "delivery_segments.tsv", "short.tsv").decode("utf-8-sig")), delimiter="\t"
        )
    )
    delivery_events = defaultdict(list)
    for row in delivery:
        delivery_events[re.search(r"event_(\d+)_", row["Audio"])[1]].append(row)
    assert delivery_events.keys() == short_events.keys()
    long_events = {}
    source_lines = {}
    source_checks = {}
    source_tables = {}
    verification = None
    for subset, batch in BATCHES.items():
        base = LONG_ROOT + batch + "/"
        source_lines[subset] = read(base + batch + ".jsonl", subset + ".jsonl").splitlines(keepends=True)
        rows = [json.loads(line) for line in source_lines[subset]]
        long_events[subset] = grouped(rows)
        source_checks[subset] = {
            row["id"]: row
            for row in map(json.loads, read(base + "audio-checks.jsonl", subset + "-audio-checks.jsonl").splitlines())
        }
        table = list(
            csv.DictReader(
                io.StringIO(read(base + "chunk_records.tsv", subset + ".tsv").decode("utf-8-sig")), delimiter="\t"
            )
        )
        source_tables[subset] = {Path(row["Record_Filename"]).stem: row for row in table}
        if subset == "nofl":
            verification = json.loads(
                read(
                    ORANGE
                    + "speech/users/qimiao/EarningsCall_Quartr_FY27_Batch2_10min_Chunks/"
                    + "NOFL_96_Events/verification.json",
                    "nofl-source-verification.json",
                )
            )
    reference_text = {}
    reference_grams = {}
    for subset, events in long_events.items():
        for event, rows in events.items():
            key = subset + ":" + event
            reference_text[key] = " ".join(row["text"] for row in sorted(rows, key=lambda row: row["chunk_index"]))
            reference_grams[key] = grams(reference_text[key])
    audit = []
    for event, rows in sorted(short_events.items(), key=lambda item: int(item[0])):
        pressure_guard()
        text = " ".join(row["text"] for row in sorted(rows, key=lambda row: int(re.search(r"seg(\d+)", row["id"])[1])))
        source_grams = grams(text)
        matches = []
        for key, target_grams in reference_grams.items():
            shared = source_grams & target_grams
            matches.append(
                {
                    "reference": key,
                    "shared_8grams": len(shared),
                    "short_coverage": len(shared) / max(len(source_grams), 1),
                    "long_coverage": len(shared) / max(len(target_grams), 1),
                    "reference_intro": reference_text[key][:3500],
                    "shared_examples": [" ".join(gram) for gram in sorted(shared)[:5]],
                }
            )
        matches.sort(key=lambda item: item["shared_8grams"], reverse=True)
        membership = [subset for subset in BATCHES if event in long_events[subset]]
        short_seconds = sum(row["audio_length"] for row in rows)
        delivered_seconds = sum(float(row["Duration_Seconds"]) for row in delivery_events[event])
        long_seconds = sum(row["audio_length"] for subset in membership for row in long_events[subset][event])
        result = {
            "event_id": event,
            "membership": membership,
            "short_rows": len(rows),
            "short_seconds": short_seconds,
            "short_delivered_rows": len(delivery_events[event]),
            "short_delivered_seconds": delivered_seconds,
            "short_under_1s_rows": sum(float(row["Duration_Seconds"]) < 1 for row in delivery_events[event]),
            "short_under_1s_seconds": sum(
                float(row["Duration_Seconds"]) for row in delivery_events[event] if float(row["Duration_Seconds"]) < 1
            ),
            "long_rows": sum(len(long_events[subset][event]) for subset in membership),
            "long_seconds": long_seconds,
            "long_minus_short_seconds": long_seconds - short_seconds,
            "long_minus_short_delivery_seconds": long_seconds - delivered_seconds,
            "short_intro": text[:3500],
            "top_matches": matches[:3],
            "same_id_matches": [match for match in matches if match["reference"].split(":")[1] == event],
        }
        audit.append(result)
        print(
            "场次比对",
            event,
            membership,
            "最佳8-gram",
            [(match["reference"], round(match["short_coverage"], 4)) for match in matches[:2]],
            flush=True,
        )
    overlap = {
        "line_zh": "研究线",
        "recorded_pst": datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(),
        "method_zh": (
            "先按event_id对齐，再比较完整参考的8-gram交集和双向覆盖；"
            "保存开场原文供公司、季度、标题逐场复核，不以公司同名判重。"
        ),
        "counts": {subset: sum(subset in event["membership"] for event in audit) for subset in BATCHES},
        "neither": sum(not event["membership"] for event in audit),
        "both": sum(len(event["membership"]) == 2 for event in audit),
        "held_351131_in_short": "351131" in short_events,
        "source_held_events": verification.get("held_events"),
        "events": audit,
    }
    save_json(args.output_dir / "overlap-audit.json", overlap)
    save_json(args.output_dir / "inputs.json", inputs)
    if not args.prepare or not any(event["membership"] for event in audit):
        return
    import soundfile as sf
    import yaml
    from datasets import disable_progress_bars

    package = types.ModuleType("verl")
    package.__path__ = [str(args.repo / "verl")]
    sys.modules.setdefault("verl", package)
    sys.path.insert(0, str(args.repo / "plugins/phimm/src"))
    from recipe.phimm.data.dataset import augment, jsonl_dataset
    from recipe.phimm.utils.audio import load_audio

    disable_progress_bars()
    selected = []
    selected_lines = []
    for subset, lines in source_lines.items():
        for line in lines:
            row = json.loads(line)
            if str(row["event_id"]) in short_events:
                selected.append((subset, row))
                selected_lines.append(line)
    assert len({row["id"] for _, row in selected}) == len(selected)
    assert {str(row["event_id"]) for _, row in selected} <= short_events.keys()
    print(
        "合并理由：沿用source_subset逐行保留NOFL/FL来源，单一data_source避免不必要分片；原始JSONL行逐字节保留。",
        flush=True,
    )

    def verify_audio(item):
        pressure_guard()
        subset, row = item
        uri = row["audio_path"]
        assert isinstance(uri, str) and uri.startswith(ORANGE)
        container_uri, locator = uri.rsplit("!", 1)
        expected_offset, expected_size = map(int, locator.split(":"))
        with bf.BlobFile(container_uri, "rb") as handle:
            packed = handle.read()
        audio, offset = unpack_record(packed, "audio")
        assert offset == expected_offset and len(audio) == expected_size
        prior = source_checks[subset][row["id"]]
        table = source_tables[subset][row["id"]]
        assert hashlib.md5(packed).hexdigest() == prior["object_md5"]
        assert len(packed) == prior["object_bytes"]
        assert sha256(audio) == prior["audio_sha256"] == table["Audio_SHA256"]
        with sf.SoundFile(io.BytesIO(audio)) as stream:
            decoded = stream.read(dtype="float32", always_2d=True)
            assert decoded.shape == (stream.frames, 1)
            assert stream.channels == 1 and stream.samplerate == 16000
            assert stream.frames == source_frames(table) == prior["frames"]
            seconds = stream.frames / stream.samplerate
            assert seconds == row["audio_length"] == prior["duration_seconds"]
            loaded, rate = load_audio({"audio": {"bytes": audio, "path": uri}}, min_dur=0)
            assert rate == stream.samplerate and len(loaded) == stream.frames
            return {
                "id": row["id"],
                "event_id": row["event_id"],
                "source_manifest": LONG_ROOT + BATCHES[subset] + "/" + BATCHES[subset] + ".jsonl",
                "audio_path": uri,
                "object_bytes": len(packed),
                "object_md5": hashlib.md5(packed).hexdigest(),
                "audio_sha256": sha256(audio),
                "frames": stream.frames,
                "sample_rate": rate,
                "channels": stream.channels,
                "subtype": stream.subtype,
                "duration_seconds": seconds,
                "manifest_duration_exact": True,
                "native_embedded_loader_passed": True,
            }

    checked = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for result in executor.map(verify_audio, selected):
            checked.append(result)
            if len(checked) % 25 == 0 or len(checked) == len(selected):
                print("逐条完整读取与解码", len(checked), "/", len(selected), flush=True)
    manifest_path = args.output_dir / (NAME + ".jsonl")
    manifest_path.write_bytes(b"".join(selected_lines))
    records = [row for _, row in selected]
    assert list(jsonl_dataset(str(manifest_path))) == records
    source = datasource(args.publish_root.rstrip("/") + "/" + manifest_path.name, NAME)
    yaml_path = args.output_dir / (NAME + ".yaml")
    yaml_path.write_text(yaml.safe_dump([source], sort_keys=False, allow_unicode=True))
    formatted = list(augment(jsonl_dataset(str(manifest_path)), **source))
    for before, after in zip(records, formatted, strict=True):
        assert before["text"] == after["reward_model"]["ground_truth"]
        assert before["keywords"] == after["extra_info"]["keywords"]
        assert after["data_source"] == NAME and after["audio_path"] == before["audio_path"]
        for key in ("event_id", "chunk_index", "audio_length", "source_subset", "source_warnings"):
            assert before[key] == after["extra_info"][key]
    for record in (records[0], records[-1]):
        loaded, rate = load_audio({"audio_path": record["audio_path"]}, min_dur=0)
        assert rate == 16000 and len(loaded) / rate == record["audio_length"]
    save_jsonl(args.output_dir / "audio-checks.jsonl", checked)
    summary = {
        "line_zh": "研究线",
        "completed_pst": datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(),
        "policy_zh": (
            "合并NOFL/FL，保留source_subset；逐字节抽取源manifest完整行，"
            "不改参考、EUR、keywords或audio_path，不重切音频。"
        ),
        "rows": len(records),
        "events": len({row["event_id"] for row in records}),
        "rows_by_subset": dict(Counter(subset for subset, _ in selected)),
        "seconds": sum(row["audio_length"] for row in records),
        "short_seconds": sum(row["audio_length"] for row in short_rows),
        "same_events_short_seconds": sum(row["short_seconds"] for row in audit if row["membership"]),
        "short_delivered_seconds": sum(float(row["Duration_Seconds"]) for row in delivery),
        "eur_literal_count": sum(row["text"].count("EUR") for row in records),
        "manifest_sha256": sha256(manifest_path.read_bytes()),
        "audio_checks_sha256": sha256((args.output_dir / "audio-checks.jsonl").read_bytes()),
        "manifest_bytes": manifest_path.stat().st_size,
        "manifest_uri": source["jsonl_paths"],
        "all_source_lines_byte_identical": True,
        "audio_full_read_decode_passed": len(checked),
        "native_embedded_loader_passed": len(checked),
        "native_uri_loader_smoke_passed": 2,
        "datasource_all_rows_passed": len(formatted),
        "nice": os.getpriority(os.PRIO_PROCESS, 0),
        "maximum_workers": 4,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "hostname": os.uname().nodename,
        "script_sha256": sha256(Path(__file__).read_bytes()),
        "elapsed_seconds": time.monotonic() - started,
    }
    save_json(args.output_dir / "summary.json", summary)
    publication = []
    if args.publish:
        filenames = (
            manifest_path.name,
            yaml_path.name,
            "audio-checks.jsonl",
            "summary.json",
            "overlap-audit.json",
            "inputs.json",
        )
        for filename in filenames:
            uri = args.publish_root.rstrip("/") + "/" + filename
            assert not bf.exists(uri), f"拒绝覆盖：{uri}"
        for filename in filenames:
            data = (args.output_dir / filename).read_bytes()
            uri = args.publish_root.rstrip("/") + "/" + filename
            with bf.BlobFile(uri, "wb") as handle:
                handle.write(data)
            with bf.BlobFile(uri, "rb") as handle:
                assert handle.read() == data
            publication.append({"uri": uri, "bytes": len(data), "sha256": sha256(data), "readback_passed": True})
        save_json(args.output_dir / "publication.json", publication)
        print("发布并完整读回", len(publication), "文件", flush=True)


if __name__ == "__main__":
    main()
