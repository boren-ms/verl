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
"""Prepare four delivered Quartr ten-minute datasets on a remote CPU node.

Keep every delivered event without overlap auditing or currency normalization.
Validate packed records, source checksums, full audio decoding and datasource
construction before optionally publishing the four manifests and audit files.
"""

import argparse
import base64
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import time
import types
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BATCHES = (
    (1, "NOFL_91_Events", "quartr_fy27_b1_lf10m_nofl91", 91),
    (2, "NOFL_96_Events", "quartr_fy27_b2_lf10m_nofl96", 96),
    (1, "FL_15_Events", "quartr_fy27_b1_lf10m_fl15", 15),
    (2, "FL_11_Events", "quartr_fy27_b2_lf10m_fl11", 11),
)
ORANGE = "az://orngwus2cresco/data/"
TIMESTAMP = re.compile(r"^\s*\[([\d.]+)\s+([\d.]+)\]\s*(.*)$")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def save_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))


def unpack_record(data, kind):
    stream = io.BytesIO(data)
    assert stream.read(len(kind)).decode().lower() == kind.lower(), kind
    assert int.from_bytes(stream.read(4), "little") == 1, kind
    assert int.from_bytes(stream.read(4), "little") == 0, kind
    size = int.from_bytes(stream.read(4), "little")
    offset = stream.tell()
    payload = stream.read(size)
    assert size > 0 and len(payload) == size and not stream.read(), kind
    return payload, offset


def flatten_transcript(text, duration):
    segments = []
    for line in text.splitlines():
        if not line.strip():
            continue
        match = TIMESTAMP.fullmatch(line)
        if match is None:
            if not segments or re.match(r"^\s*\[[\d.]", line):
                raise ValueError(f"Missing or malformed timestamp: {line[:120]!r}")
            segments[-1] += "\n" + line
            continue
        start, end = float(match[1]), float(match[2])
        assert math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= duration + 0.011
        segments.append(match[3])
    assert segments
    return " ".join(segments), len(segments)


def source_frames(row):
    return int(row.get("Duration_Frames") or row.get("Audio_Frames") or row["Frames"])


def row_stats(rows):
    durations = [row["audio_length"] for row in rows]
    return {
        "events": len({row["event_id"] for row in rows}),
        "rows": len(rows),
        "seconds": math.fsum(durations),
        "hours": math.fsum(durations) / 3600,
        "mean_seconds": math.fsum(durations) / len(durations),
        "minimum_seconds": min(durations),
        "maximum_seconds": max(durations),
    }


def datasource(uri, name):
    return {
        "dataset_name": "jsonl",
        "jsonl_paths": uri,
        "add_task_info": {"style": "verb", "language": "English", "lang_hint": True},
        "post_process": {
            "add_field": {"fields": {"data_source": name}},
            "verl_format": {
                "prompt_key": "prompt",
                "extra_keys": ["event_id", "chunk_index", "audio_length", "source_subset", "source_warnings"],
            },
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--publish-root", required=True)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    assert os.getpriority(os.PRIO_PROCESS, 0) == 19
    thread_names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    assert all(os.environ.get(name) == "1" for name in thread_names)
    assert args.publish_root.startswith(ORANGE + "boren/data/Training/")
    import blobfile as bf
    import soundfile as sf
    import yaml
    from datasets import disable_progress_bars

    package = types.ModuleType("verl")
    package.__path__ = [str(args.repo / "verl")]
    sys.modules.setdefault("verl", package)
    sys.path.insert(0, str(args.repo / "plugins/phimm/src"))
    from recipe.phimm.data.dataset import augment, jsonl_dataset, process_ds
    from recipe.phimm.utils.audio import load_audio

    disable_progress_bars()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    inventories = {}
    transfer_checks = []
    for batch in (1, 2):
        source_path = args.inventory_dir / f"batch{batch}-source.json"
        inventory = json.loads(source_path.read_text())
        expected = {"speech/" + item["name"]: item for item in inventory}
        assert len(expected) == len(inventory) and all(item["md5"] for item in inventory)
        inventories[batch] = expected
        base = ORANGE + f"speech/users/qimiao/EarningsCall_Quartr_FY27_Batch{batch}_10min_Chunks/"
        pending = [base]
        actual = {}
        while pending:
            for entry in bf.scandir(pending.pop()):
                if entry.is_dir:
                    pending.append(entry.path)
                else:
                    actual[entry.path.removeprefix(ORANGE)] = entry.stat
        assert set(actual) == set(expected), (batch, set(expected) - set(actual), set(actual) - set(expected))
        for name, metadata in expected.items():
            assert actual[name].size == metadata["size"], name
            assert actual[name].md5 == base64.b64decode(metadata["md5"]).hex(), name
        transfer_checks.append(
            {
                "batch": batch,
                "objects": len(actual),
                "bytes": sum(item.size for item in actual.values()),
                "names_sizes_md5_match": True,
                "source_inventory_sha256": sha256(source_path.read_bytes()),
            }
        )
    save_json(args.output_dir / "transfer-verification.json", transfer_checks)
    summary = {
        "line_zh": "研究线",
        "overlap_policy_zh": "按主人要求未做去重叠",
        "excluded_event_ids": [],
        "nice": 19,
        "maximum_workers": 4,
        "thread_limits": {name: os.environ[name] for name in thread_names},
        "preparation_script_sha256": sha256(Path(__file__).read_bytes()),
        "dataset_implementation_sha256": sha256(
            (args.repo / "plugins/phimm/src/recipe/phimm/data/dataset.py").read_bytes()
        ),
        "audio_loader_implementation_sha256": sha256(
            (args.repo / "plugins/phimm/src/recipe/phimm/utils/audio.py").read_bytes()
        ),
        "batches": {},
    }
    started = time.monotonic()
    for batch, subset, name, event_count in BATCHES:
        prefix = f"speech/users/qimiao/EarningsCall_Quartr_FY27_Batch{batch}_10min_Chunks/{subset}/"
        base = ORANGE + prefix
        expected = inventories[batch]
        output = args.output_dir / name
        output.mkdir()

        def read_object(relative, expected=expected):
            with bf.BlobFile(ORANGE + relative, "rb") as handle:
                data = handle.read()
            assert len(data) == expected[relative]["size"], relative
            assert base64.b64encode(hashlib.md5(data).digest()).decode() == expected[relative]["md5"], relative
            return data

        table_bytes = read_object(prefix + "chunk_records.tsv")
        (output / "chunk_records.tsv").write_bytes(table_bytes)
        source_rows = list(csv.DictReader(io.StringIO(table_bytes.decode("utf-8-sig")), delimiter="\t"))
        source_metadata = {}
        for filename in ("README.txt", "generation_metadata.json", "verification.json"):
            if prefix + filename in expected:
                content = read_object(prefix + filename).decode("utf-8-sig")
                source_metadata[filename] = json.loads(content) if filename.endswith(".json") else content
        assert len({row["Chunk_Set"] for row in source_rows}) == len(source_rows)
        assert {prefix + row["Chunk_Set"] + ".audio" for row in source_rows} == {
            path for path in expected if path.startswith(prefix) and path.endswith(".audio")
        }

        def verify_record(row, prefix=prefix, subset=subset):
            stem = prefix + row["Chunk_Set"]
            audio_bytes = read_object(stem + ".audio")
            audio, offset = unpack_record(audio_bytes, "audio")
            info_bytes = read_object(stem + ".info")
            info = json.loads(unpack_record(info_bytes, "info")[0])
            assert info["filename"] == row["Record_Filename"]
            filename = re.fullmatch(r"event_(\d+)_chunk(\d+)\.wav", row["Record_Filename"])
            assert filename and filename[1] == row["Event_ID"] and int(filename[2]) == int(row["Chunk_Index"])
            assert row["Record_Index"] == "0"
            transcription_bytes = read_object(stem + ".transcription")
            transcription = unpack_record(transcription_bytes, "transcription")[0]
            transcript_hash = (
                row.get("Timestamped_Transcript_SHA256") or row.get("Transcription_SHA256") or row["Transcript_SHA256"]
            )
            if transcript_hash:
                assert sha256(transcription) == transcript_hash, row["Chunk_Set"]
            assert sha256(audio) == row["Audio_SHA256"], row["Chunk_Set"]
            metadata = json.loads(read_object(stem + ".json"))
            assert len(metadata["fileInfo"]) == 1 and metadata["fileInfo"][0]["count"] == 1
            with sf.SoundFile(io.BytesIO(audio)) as stream:
                decoded = stream.read(dtype="float32", always_2d=True)
                assert len(decoded) == stream.frames and decoded.shape[1] == stream.channels
                assert stream.samplerate == 16000 and stream.channels == 1
                frames = source_frames(row)
                assert frames == stream.frames
                duration = frames / stream.samplerate
                assert math.isfinite(duration) and duration > 0
                assert abs(metadata["fileInfo"][0]["duration"] - duration) <= 0.011
                if row.get("Duration_Seconds"):
                    assert abs(float(row["Duration_Seconds"]) - duration) <= 0.0005 + 1 / stream.samplerate
                tagged_text, segment_count = flatten_transcript(transcription.decode("utf-8-sig"), duration)
                expected_segments = int(row.get("Segment_Count") or row["Output_Segments"])
                assert segment_count == expected_segments
                uri = ORANGE + stem + f".audio!{offset}:{len(audio)}"
                native, native_rate = load_audio({"audio": {"bytes": audio, "path": uri}}, min_dur=0)
                assert native.ndim == 1 and native_rate == stream.samplerate and len(native) == frames
                record = {
                    "id": Path(row["Record_Filename"]).stem,
                    "event_id": row["Event_ID"],
                    "chunk_index": int(row["Chunk_Index"]),
                    "chunk_set": row["Chunk_Set"],
                    "audio_path": uri,
                    "audio_length": duration,
                    "display_ne_tagged": tagged_text,
                    "language": "English",
                    "lang_hint": True,
                    "source_subset": subset,
                    "source_warnings": row.get("Warnings") or "",
                    "source_correction": row.get("Correction") or "",
                }
                checks = {
                    "id": record["id"],
                    "chunk_set": row["Chunk_Set"],
                    "audio_path": uri,
                    "object_bytes": len(audio_bytes),
                    "object_md5": hashlib.md5(audio_bytes).hexdigest(),
                    "audio_sha256": sha256(audio),
                    "transcription_sha256": sha256(transcription),
                    "frames": frames,
                    "sample_rate": stream.samplerate,
                    "channels": stream.channels,
                    "subtype": stream.subtype,
                    "duration_seconds": duration,
                    "native_embedded_loader_passed": True,
                    "timestamped_segments": segment_count,
                }
            return record, checks

        verified = []
        with ThreadPoolExecutor(max_workers=4) as executor:
            for index, result in enumerate(executor.map(verify_record, source_rows), 1):
                verified.append(result)
                if index % 100 == 0 or index == len(source_rows):
                    print(name, "完整读取与解码", index, "/", len(source_rows), flush=True)
        delivered = [row for row, _ in verified]
        checks = [check for _, check in verified]
        assert delivered
        assert len({row["id"] for row in delivered}) == len(delivered)
        raw_path = output / "raw.jsonl"
        save_jsonl(raw_path, delivered)
        cleaned = list(
            process_ds(
                jsonl_dataset(str(raw_path)),
                rename_fields={"mappings": {"text": "display_ne_tagged"}},
                clean_tagged_text={},
            )
        )
        original = [row for row in cleaned if row["audio_length"] >= 1]
        assert {row["event_id"] for row in original} == {row["event_id"] for row in delivered}
        manifest_path = output / f"{name}.jsonl"
        save_jsonl(manifest_path, original)
        raw_path.unlink()
        source = datasource(args.publish_root.rstrip("/") + f"/{name}/{name}.jsonl", name)
        yaml_path = output / f"{name}.yaml"
        yaml_path.write_text(yaml.safe_dump([source], sort_keys=False, allow_unicode=True))
        loaded = jsonl_dataset(str(manifest_path))
        assert list(loaded) == original
        formatted = list(augment(loaded, **source))
        for before, after in zip(original, formatted, strict=True):
            assert before["text"] == after["reward_model"]["ground_truth"]
            assert before["keywords"] == after["extra_info"]["keywords"]
            assert after["extra_info"]["language"] == "English"
            assert after["data_source"] == name and after["audio_path"] == before["audio_path"]
            assert after["extra_info"]["audio_length"] == before["audio_length"]
        for row in (original[0], original[-1]):
            native, native_rate = load_audio({"audio_path": row["audio_path"]}, min_dur=0)
            assert native_rate == 16000 and abs(len(native) / native_rate - row["audio_length"]) < 1 / native_rate
        save_jsonl(output / "audio-checks.jsonl", checks)
        result = {
            "directory_declared_events": event_count,
            "matches_directory_event_count": len({row["event_id"] for row in delivered}) == event_count,
            "delivery": row_stats(delivered),
            "prepared": row_stats(original),
            "under_1s_count": sum(row["audio_length"] < 1 for row in delivered),
            "excluded_under_1s_ids": [row["id"] for row in delivered if row["audio_length"] < 1],
            "empty_cleaned_references": sum(not row["text"].strip() for row in original),
            "rows_with_source_warnings": sum(bool(row["source_warnings"]) for row in original),
            "rows_with_source_corrections": sum(bool(row["source_correction"]) for row in original),
            "sample_rates": dict(Counter(check["sample_rate"] for check in checks)),
            "channel_counts": dict(Counter(check["channels"] for check in checks)),
            "subtypes": dict(Counter(check["subtype"] for check in checks)),
            "checked_audio_records": len(checks),
            "native_embedded_loader_passed": len(checks),
            "native_uri_loader_smoke_passed": 2,
            "datasource_all_rows_passed": len(formatted),
            "jsonl_uri": source["jsonl_paths"],
            "yaml_relative_path": (
                f"plugins/phimm/src/recipe/phimm/config/data/train_data/offline_audio/split/{name}.yaml"
            ),
            "manifest_bytes": manifest_path.stat().st_size,
            "manifest_sha256": sha256(manifest_path.read_bytes()),
            "audio_checks_sha256": sha256((output / "audio-checks.jsonl").read_bytes()),
            "source_tsv_sha256": sha256(table_bytes),
            "language_policy_zh": (
                "与现有 FL 数据一致，任务为 English、verb、lang_hint=true；"
                "不推测逐段外语种，FL 自闭合标记按现有 clean_tagged_text 清理。"
            ),
            "reference_policy_zh": (
                "仅移除每行开头的时间戳，再调用现有 clean_tagged_text 清理标记与提取 keywords；不改写 EUR。"
            ),
            "source_metadata": source_metadata,
        }
        save_json(output / "preparation.json", result)
        summary["batches"][name] = result
        print(name, json.dumps(result["prepared"], ensure_ascii=False), flush=True)
    summary["elapsed_seconds"] = time.monotonic() - started
    save_json(args.output_dir / "summary.json", summary)
    publication = []
    if args.publish:
        for path in sorted(args.output_dir.rglob("*")):
            if not path.is_file():
                continue
            uri = args.publish_root.rstrip("/") + "/" + path.relative_to(args.output_dir).as_posix()
            data = path.read_bytes()
            assert not bf.exists(uri), uri
            with bf.BlobFile(uri, "wb") as handle:
                handle.write(data)
            with bf.BlobFile(uri, "rb") as handle:
                assert handle.read() == data, uri
            publication.append({"uri": uri, "bytes": len(data), "sha256": sha256(data), "readback_passed": True})
        save_json(args.output_dir / "publication.json", publication)
        print("发布并完整读回", len(publication), "文件", flush=True)


if __name__ == "__main__":
    main()
