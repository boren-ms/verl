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
"""Prepare audited English CNN session and non-overlapping 60–90 second manifests."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

SOURCE = "az://orngwus2cresco/data/boren/data/diarization/cnn_speakerid/utt_index/en.jsonl"
DESTINATION = "az://orngwus2cresco/data/boren/data/diarization/cnn_speakerid/longform_v1"
RATE = 16000
GENERIC = re.compile(
    r"UNIDENTIFIED|UNNAMED|UNKNOWN|UNINTELLIGIBLE|UNRECOGNIZ|ANNOUNCER|CROWD|"
    r"^(?:(?:MALE|FEMALE|MAN|WOMAN|SPEAKER|VOICE|CHILD)(?:\s*\d+)?|ALL|GROUP|AUDIENCE)$",
    re.IGNORECASE,
)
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
]


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def frames(row):
    duration = row["audio_length"]
    if (
        isinstance(duration, bool)
        or not isinstance(duration, int | float)
        or not math.isfinite(duration)
        or duration <= 0
    ):
        raise ValueError(f"Invalid measured WAV duration: {row.get('utt_id')}")
    result = round(duration * RATE)
    if result <= 0 or abs(result / RATE - duration) > 1e-9:
        raise ValueError(f"Duration is not an exact 16 kHz frame count: {row.get('utt_id')}")
    return result


def distribution(values):
    ordered = sorted(values)
    quantiles = (("p1", 0.01), ("p5", 0.05), ("p50", 0.5), ("p90", 0.9), ("p95", 0.95), ("p99", 0.99))
    if not ordered:
        return {"count": 0, "min": None, "max": None, **dict.fromkeys(name for name, _ in quantiles)}
    return {
        "count": len(ordered),
        "min": ordered[0],
        "max": ordered[-1],
        **{name: ordered[math.floor((len(ordered) - 1) * quantile)] for name, quantile in quantiles},
    }


def validate(row):
    for key in ("utt_id", "episode_id", "speaker_name", "text", "audio_path"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"Missing nonempty string {key}")
    if not row["episode_id"].startswith("ENGLISH/"):
        raise ValueError("Only the English index is accepted")
    if type(row.get("cue")) is not int or row["cue"] < 1:
        raise ValueError("cue must be a positive integer; absent source cues are gaps, not null rows")
    for key in ("start_ms", "end_ms"):
        if type(row.get(key)) is not int or row[key] < 0:
            raise ValueError(f"Invalid {key}")
    if row["end_ms"] <= row["start_ms"]:
        raise ValueError("Invalid source time interval")
    selector = re.fullmatch(r"az://[^;]+\.audio:(\d+):(\d+)", row["audio_path"])
    if not selector or not 0 <= int(selector[2]) < int(selector[1]):
        raise ValueError("Expected an unchanged chunk audio spec")
    frames(row)


def index_source(source, database):
    digest = hashlib.sha256()
    connection = sqlite3.connect(database)
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute(
        "CREATE TABLE utterances (episode TEXT, cue INTEGER, raw TEXT, PRIMARY KEY(episode,cue)) WITHOUT ROWID"
    )
    connection.execute("CREATE TABLE metadata (raw TEXT)")
    names, durations, lids = Counter(), Counter(), Counter()
    total_frames = 0
    rows = 0
    with Path(source).open("rb") as stream:
        batch = []
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            validate(row)
            batch.append((row["episode_id"], row["cue"], line.decode().rstrip("\n")))
            names[row["speaker_name"]] += 1
            durations[row["speaker_name"]] += frames(row)
            lids[row.get("lid")] += 1
            total_frames += frames(row)
            rows += 1
            if len(batch) == 4096:
                connection.executemany("INSERT INTO utterances VALUES (?,?,?)", batch)
                batch.clear()
        connection.executemany("INSERT INTO utterances VALUES (?,?,?)", batch)
    metadata = {
        "source_uri": SOURCE,
        "source_sha256": digest.hexdigest(),
        "input_utterances": rows,
        "input_audio_frames": total_frames,
        "input_audio_seconds": total_frames / RATE,
        "speaker_names": dict(names),
        "speaker_frames": dict(durations),
        "lid_counts": dict(lids),
    }
    connection.execute("INSERT INTO metadata VALUES (?)", (encoded(metadata),))
    connection.commit()
    return connection, metadata


def cue_breakpoints(rows, source_gaps):
    result = []
    for previous, current in itertools.pairwise(rows):
        if current["cue"] != previous["cue"] + 1:
            result.append(
                encoded(
                    {
                        "after_cue": previous["cue"],
                        "before_cue": current["cue"],
                        "omitted_cue_count": current["cue"] - previous["cue"] - 1,
                        "source_missing_cue_count": sum(
                            end - start + 1
                            for start, end in source_gaps
                            if previous["cue"] < start and end < current["cue"]
                        ),
                        "source_time_gap_ms": current["start_ms"] - previous["end_ms"],
                    }
                )
            )
    return result


def sample(rows, kind, window_index, source_gaps):
    episode = rows[0]["episode_id"]
    identifier = episode if kind == "session" else f"{episode}/window{window_index:06d}"
    names = list(dict.fromkeys(row["speaker_name"] for row in rows))
    labels = {name: str(index + 1) for index, name in enumerate(names)}
    speakers = [labels[row["speaker_name"]] for row in rows]
    lengths = [frames(row) / RATE for row in rows]
    duration = sum(frames(row) for row in rows) / RATE
    texts = [row["text"] for row in rows]
    return {
        "id": f"cnn_{kind}:{identifier}",
        "language": "English",
        "episode_id": episode,
        "parent_audio_path": identifier,
        "audio_path": [row["audio_path"] for row in rows],
        "text": " ".join(texts),
        "segment_reference_texts": texts,
        "n_segments": len(rows),
        "reference_scope": "parent",
        "seg_start": 0.0,
        "seg_end": duration,
        "speaker": speakers,
        "speaker_names": names,
        "audio_length": lengths,
        "total_audio_length": duration,
        "speaker_switches": sum(previous != current for previous, current in itertools.pairwise(speakers)),
        "cue_indices": [row["cue"] for row in rows],
        "cue_breakpoints_json": cue_breakpoints(rows, source_gaps),
        "source_utt_ids": [row["utt_id"] for row in rows],
        "source_start_ms": [row["start_ms"] for row in rows],
        "source_end_ms": [row["end_ms"] for row in rows],
    }


def cut_windows(rows, minimum=60 * RATE, maximum=90 * RATE):
    windows, dropped = [], []
    pending = []
    pending_frames = 0
    run_start = 0

    def finish(reason):
        nonlocal pending, pending_frames, run_start
        if pending:
            if len(windows) > run_start and sum(frames(row) for row in windows[-1]) + pending_frames <= maximum:
                windows[-1].extend(pending)
            else:
                dropped.append((reason, pending))
        pending, pending_frames = [], 0
        run_start = len(windows)

    for row in rows:
        if GENERIC.search(row["speaker_name"]):
            finish("generic_break_tail")
            continue
        duration = frames(row)
        if duration > maximum:
            finish("oversized_break_tail")
            dropped.append(("oversized_utterance", [row]))
            continue
        if pending_frames + duration > maximum:
            finish("overflow_prefix")
        pending.append(row)
        pending_frames += duration
        if pending_frames >= minimum:
            windows.append(pending)
            pending, pending_frames = [], 0
    finish("episode_tail")
    used = [row["utt_id"] for window in windows for row in window]
    omitted = [row["utt_id"] for _, group in dropped for row in group]
    expected = [row["utt_id"] for row in rows if not GENERIC.search(row["speaker_name"])]
    if len(set(used + omitted)) != len(used + omitted) or Counter(used + omitted) != Counter(expected):
        raise ValueError("Window partition duplicated or lost a named utterance")
    if any(not minimum <= sum(frames(row) for row in window) <= maximum for window in windows):
        raise ValueError("A window lies outside the 60–90 second interval")
    return windows, dropped


def validation_source(kind, uri):
    return {
        "dataset_name": "jsonl",
        "jsonl_block_size": 67108864,
        "val_batch_size": -1,
        "jsonl_paths": uri,
        "add_task_info": {"style": "verb", "language": "English", "lang_hint": True},
        "post_process": {
            "add_field": {"fields": {"data_source": f"cnn_{kind}"}},
            "verl_format": {"prompt_key": "prompt", "extra_keys": EXTRA_KEYS},
        },
    }


class Audit:
    def __init__(self):
        self.duration_frames = []
        self.segment_frames = []
        self.speakers = Counter()
        self.switches = []
        self.segments = []
        self.breakpoints = 0
        self.word_rates = {name: [] for name in ("all", "lt10s", "10to30s", "30to60s", "60to90s")}
        self.word_rate_outliers = {name: {"utterances": 0, "audio_frames": 0} for name in ("below60", "above300")}

    def add(self, row):
        self.duration_frames.append(round(row["total_audio_length"] * RATE))
        self.segment_frames.extend(round(duration * RATE) for duration in row["audio_length"])
        self.speakers[len(row["speaker_names"])] += 1
        self.switches.append(row["speaker_switches"])
        self.segments.append(row["n_segments"])
        self.breakpoints += len(row["cue_breakpoints_json"])
        for text, duration in zip(row["segment_reference_texts"], row["audio_length"], strict=True):
            word_rate = len(text.split()) * 60 / duration
            bucket = (
                "lt10s" if duration < 10 else "10to30s" if duration < 30 else "30to60s" if duration < 60 else "60to90s"
            )
            self.word_rates["all"].append(word_rate)
            self.word_rates[bucket].append(word_rate)
            outlier = "below60" if word_rate < 60 else "above300" if word_rate > 300 else None
            if outlier:
                self.word_rate_outliers[outlier]["utterances"] += 1
                self.word_rate_outliers[outlier]["audio_frames"] += round(duration * RATE)

    def summary(self, limit):
        return {
            "samples": len(self.duration_frames),
            "utterances": sum(self.segments),
            "total_audio_frames": sum(self.duration_frames),
            "total_audio_seconds": sum(self.duration_frames) / RATE,
            "duration_seconds": distribution([duration / RATE for duration in self.duration_frames]),
            "utterance_duration_seconds": distribution([duration / RATE for duration in self.segment_frames]),
            "speakers_per_sample": dict(sorted(self.speakers.items())),
            "speaker_switches_total": sum(self.switches),
            "speaker_switches_per_sample": distribution(self.switches),
            "segments_per_sample": distribution(self.segments),
            "cue_breakpoints": self.breakpoints,
            "word_rate_audit": {
                "word_count_definition": "len(reference_text.split()); raw audio duration; no extra filtering",
                "bucket_intervals_seconds": {
                    "lt10s": "(0,10)",
                    "10to30s": "[10,30)",
                    "30to60s": "[30,60)",
                    "60to90s": "[60,90]",
                },
                "words_per_minute": {name: distribution(values) for name, values in self.word_rates.items()},
                "outliers": {
                    name: {
                        **values,
                        "audio_seconds": values["audio_frames"] / RATE,
                        "utterance_fraction": values["utterances"] / sum(self.segments) if self.segments else 0,
                        "audio_duration_fraction": values["audio_frames"] / sum(self.duration_frames)
                        if self.duration_frames
                        else 0,
                    }
                    for name, values in self.word_rate_outliers.items()
                },
            },
            "decoder_max_audio_dur": limit,
            "samples_exceeding_limit_by_total_duration": 0
            if limit is None
            else sum(duration / RATE > limit for duration in self.duration_frames),
            "segments_exceeding_decoder_limit": 0
            if limit is None
            else sum(duration / RATE > limit for duration in self.segment_frames),
            "utterances_below_decoder_min_0_16s": sum(duration < 0.16 * RATE for duration in self.segment_frames),
            "decoder_edge_padding_seconds": sum(
                max(0, round(0.16 * RATE) - duration) for duration in self.segment_frames
            )
            / RATE,
        }


def prepare(args):
    directory = Path(args.output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    maximum_utterance_seconds = getattr(args, "max_utterance_seconds", 90)
    maximum_utterance_frames = round(maximum_utterance_seconds * RATE) if maximum_utterance_seconds else None
    database = Path(args.database)
    if database.exists():
        connection = sqlite3.connect(database)
        metadata = json.loads(connection.execute("SELECT raw FROM metadata").fetchone()[0])
        with Path(args.source_file).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != metadata["source_sha256"]:
            raise ValueError("Cached database does not match the source manifest")
    else:
        connection, metadata = index_source(args.source_file, database)
    if args.expected_sha256 and args.expected_sha256 != metadata["source_sha256"]:
        raise ValueError("Published input SHA256 disagrees with the source")
    generic_names = {
        name: {"utterances": count, "audio_seconds": metadata["speaker_frames"][name] / RATE}
        for name, count in sorted(metadata["speaker_names"].items(), key=lambda item: (-item[1], item[0]))
        if GENERIC.search(name)
    }
    with (directory / "speaker_names.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(("name", "utterances", "audio_seconds", "generic"))
        for name, count in sorted(metadata["speaker_names"].items(), key=lambda item: (-item[1], item[0])):
            writer.writerow((name, count, metadata["speaker_frames"][name] / RATE, name in generic_names))
    audits = {kind: Audit() for kind in ("session", "chunk60_90")}
    handles, hashes, written = {}, {}, Counter()
    for kind in audits:
        (directory / kind).mkdir()
        handles[kind] = (directory / kind / "en.jsonl").open("wb")
        hashes[kind] = hashlib.sha256()
    source_gaps_count = missing_cues = episodes = empty_sessions = 0
    dropped_frames, dropped_utterances = Counter(), Counter()
    excluded_frames = excluded_count = 0
    (directory / "_excluded").mkdir()
    excluded_stream = (directory / "_excluded/utterances.jsonl").open("w")
    drop_stream = (directory / "dropped_utterances.jsonl").open("w")
    sample_stream = (directory / "sample_audit.jsonl").open("w")
    episode_stream = (directory / "episode_audit.jsonl").open("w")
    for episode, records in itertools.groupby(
        connection.execute("SELECT episode,raw FROM utterances ORDER BY episode,cue"), key=lambda item: item[0]
    ):
        rows = [json.loads(raw) for _, raw in records]
        episodes += 1
        gaps = [
            (previous["cue"] + 1, current["cue"] - 1)
            for previous, current in itertools.pairwise(rows)
            if current["cue"] > previous["cue"] + 1
        ]
        source_gaps_count += len(gaps)
        missing_cues += sum(end - start + 1 for start, end in gaps)
        excluded = [
            row
            for row in rows
            if row["speaker_name"] not in generic_names
            and maximum_utterance_frames is not None
            and frames(row) > maximum_utterance_frames
        ]
        excluded_ids = {row["utt_id"] for row in excluded}
        named = [row for row in rows if row["speaker_name"] not in generic_names and row["utt_id"] not in excluded_ids]
        for row in excluded:
            excluded_frames += frames(row)
            excluded_count += 1
            excluded_stream.write(encoded(row) + "\n")
        windows, dropped = cut_windows(rows)
        empty_sessions += not named
        episode_stream.write(
            encoded(
                {
                    "episode_id": episode,
                    "input_utterances": len(rows),
                    "named_utterances": len(named),
                    "excluded_long_utterances": len(excluded),
                    "source_missing_cue_ranges": gaps,
                    "chunk60_90_samples": len(windows),
                }
            )
            + "\n"
        )
        for reason, group in dropped:
            dropped_frames[reason] += sum(frames(row) for row in group)
            dropped_utterances[reason] += len(group)
            drop_stream.write(
                encoded(
                    {
                        "episode_id": episode,
                        "reason": reason,
                        "audio_frames": sum(frames(row) for row in group),
                        "source_utt_ids": [row["utt_id"] for row in group],
                        "cue_indices": [row["cue"] for row in group],
                    }
                )
                + "\n"
            )
        for kind, groups in (("session", [named] if named else []), ("chunk60_90", windows)):
            for index, group in enumerate(groups):
                result = sample(group, kind, index, gaps)
                audits[kind].add(result)
                sample_stream.write(
                    encoded(
                        {
                            "id": result["id"],
                            "audio_seconds": result["total_audio_length"],
                            "n_segments": result["n_segments"],
                            "speakers": len(result["speaker_names"]),
                            "switches": result["speaker_switches"],
                        }
                    )
                    + "\n"
                )
                if not args.sample_limit or written[kind] < args.sample_limit:
                    data = (encoded(result) + "\n").encode()
                    handles[kind].write(data)
                    hashes[kind].update(data)
                    written[kind] += 1
        if episodes % 500 == 0:
            print(encoded({"episodes_processed": episodes}), flush=True)
    for stream in [*handles.values(), drop_stream, sample_stream, episode_stream, excluded_stream]:
        stream.close()
    skipped_frames = sum(metadata["speaker_frames"][name] for name in generic_names)
    skipped_count = sum(item["utterances"] for item in generic_names.values())
    if (
        audits["session"].summary(None)["total_audio_frames"] + skipped_frames + excluded_frames
        != metadata["input_audio_frames"]
    ):
        raise ValueError("Session duration conservation failed")
    if (
        audits["chunk60_90"].summary(None)["total_audio_frames"] + sum(dropped_frames.values()) + skipped_frames
        != metadata["input_audio_frames"]
    ):
        raise ValueError("Chunk duration conservation failed")
    audit = {
        "updated_pst": datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(),
        "line": "研究线",
        "base_commit": args.base_commit,
        "source_uri": SOURCE,
        "source_sha256": metadata["source_sha256"],
        "input_utterances": metadata["input_utterances"],
        "input_audio_seconds": metadata["input_audio_seconds"],
        "input_episodes": episodes,
        "empty_named_sessions": empty_sessions,
        "max_utterance_seconds_session": maximum_utterance_seconds or None,
        "excluded_long_utterances_session": excluded_count,
        "excluded_long_audio_seconds_session": excluded_frames / RATE,
        "excluded_manifest": "_excluded/utterances.jsonl",
        "context_at_exclusion": (
            "session 保持一个 episode 一个 sample；记录 cue 断点但不重置 reference context；窗口硬断开"
        ),
        "languages": ["en"],
        "excluded_language": "es：按 2026-12-18 主人要求不生成，不混入 en；目录语言标签本身不构成 LID 验证",
        "source_lid_counts": metadata["lid_counts"],
        "sample_rate": RATE,
        "percentile_rule": "sorted[floor((n-1)*p)]",
        "generic_name_regex": GENERIC.pattern,
        "generic_names": generic_names,
        "generic_unique_names": len(generic_names),
        "skipped_generic_utterances": skipped_count,
        "skipped_generic_audio_seconds": skipped_frames / RATE,
        "source_missing_cue_breaks": source_gaps_count,
        "source_missing_cues": missing_cues,
        "dropped_audio_seconds_by_reason": {key: value / RATE for key, value in dropped_frames.items()},
        "dropped_total_audio_seconds": sum(dropped_frames.values()) / RATE,
        "dropped_tail_audio_seconds": sum(
            value for key, value in dropped_frames.items() if key != "oversized_utterance"
        )
        / RATE,
        "dropped_utterances_by_reason": dict(dropped_utterances),
        "duration_conservation_verified": True,
        "format": "reference_context: one sentence chunk spec per list element; segment-wise decoding",
        "decoder_limit_scope": "max_audio_dur applies to each sentence, not the summed parent duration",
        "datasets": {
            kind: {
                **value.summary(args.decoder_max_audio_dur),
                "manifest_samples": written[kind],
                "manifest_sha256": hashes[kind].hexdigest(),
                "preview_only": bool(args.sample_limit),
            }
            for kind, value in audits.items()
        },
    }
    (directory / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    connection.close()
    print(
        encoded(
            {"output_dir": str(directory), "datasets": audit["datasets"], "skipped_generic_utterances": skipped_count}
        ),
        flush=True,
    )
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-file", required=True)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--database", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=20,
        help="Only write this many rows per manifest; 0 writes the full release after dry-run",
    )
    parser.add_argument("--base-commit", required=True)
    parser.add_argument("--decoder-max-audio-dur", type=float)
    parser.add_argument(
        "--max-utterance-seconds", type=float, default=90, help="Session exclusion threshold; 0 disables it"
    )
    args = parser.parse_args()
    if args.sample_limit < 0:
        parser.error("--sample-limit must be nonnegative")
    if not math.isfinite(args.max_utterance_seconds) or args.max_utterance_seconds < 0:
        parser.error("--max-utterance-seconds must be finite and nonnegative")
    prepare(args)


if __name__ == "__main__":
    main()
