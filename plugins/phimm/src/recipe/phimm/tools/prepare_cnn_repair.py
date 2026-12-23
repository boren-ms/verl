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
"""为 CNN 参考文本修复导出唯一源句及排除原因。"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from recipe.phimm.tools.prepare_cnn_longform_v1a import encoded, gt90_rows, read_rows, source_utterances


def repair_row(utterance, reason):
    duration = utterance.get("audio_length", utterance.get("duration"))
    if not duration or "#" in utterance["audio_path"]:
        raise ValueError("Repair input must identify a complete source utterance")
    return dict(
        utt_id=utterance["utt_id"],
        episode_id=utterance["episode_id"],
        cue=utterance["cue"],
        speaker_name=utterance["speaker_name"],
        audio_path=utterance["audio_path"],
        duration=duration,
        source_start_ms=utterance["start_ms"],
        source_end_ms=utterance["end_ms"],
        text=utterance["text"],
        words_per_minute=len(utterance["text"].split()) * 60 / duration,
        reason=reason,
    )


def prepare(input_dir, alignments, release_dir, expected_gt90_count=None):
    root = Path(release_dir)
    sources, rows = {}, {}
    for parent in read_rows(Path(input_dir) / "session/en.jsonl"):
        for utterance in source_utterances(parent):
            if utterance["audio_length"] > 40:
                utterance["speaker_name"] = parent["speaker_names"][int(utterance["speaker"]) - 1]
                if utterance["utt_id"] in sources:
                    raise ValueError("Duplicate session source utterance")
                sources[utterance["utt_id"]] = utterance
    historical = list(gt90_rows(input_dir))
    for utterance in historical:
        identifier = utterance["utt_id"]
        if identifier in sources:
            raise ValueError("Duplicate restored source utterance")
        sources[identifier] = utterance
        if utterance["audio_length"] > 300:
            rows[(identifier, "gt90s_over_aligner_limit")] = repair_row(utterance, "gt90s_over_aligner_limit")
    if expected_gt90_count is not None and len(historical) != expected_gt90_count:
        raise ValueError("Unexpected historical gt90s count")
    reasons = {
        "alignment_empty_segment": "alignment_empty",
        "alignment_invalid_word_interval": "alignment_invalid_timestamp",
        "alignment_nonmonotonic_intervals": "alignment_invalid_timestamp",
    }
    paths = sorted(Path(alignments).glob("part-*.jsonl")) if Path(alignments).is_dir() else [Path(alignments)]
    seen = set()
    for path in paths:
        for aligned in read_rows(path):
            identifier = aligned["utt_id"]
            if identifier in seen or identifier not in sources:
                raise ValueError("Duplicate or unknown alignment source")
            seen.add(identifier)
            if error := aligned.get("error"):
                if error not in reasons:
                    raise ValueError(f"Unclassified alignment failure: {error}")
                reason = reasons[error]
                if sources[identifier]["audio_length"] > 90:
                    if reason != "alignment_invalid_timestamp":
                        raise ValueError("gt90 empty slices must be retained in the alignment journal")
                    reason = "gt90s_invalid_timestamp"
                rows[(identifier, reason)] = repair_row(sources[identifier], reason)
    if seen != {identifier for identifier, source in sources.items() if source["audio_length"] <= 300}:
        raise ValueError("Alignment journal does not cover every source long utterance")
    ranges = {}
    for kind in ("session", "chunk60_90"):
        removed_paths = [
            root / kind / "excluded_low_wpm_slices.jsonl",
            root / kind / "excluded_gt90_empty_slices.jsonl",
        ]
        for removed in (row for path in removed_paths if path.exists() for row in read_rows(path)):
            identifier = removed["utt_id"]
            if any(key[0] == identifier for key in rows):
                raise ValueError("A source cannot be both wholly rejected and partially retained")
            utterance = sources[identifier]
            start, end = removed["source_offset_start"], removed["source_offset_end"]
            if not 0 <= start < end <= utterance["audio_length"] + 1e-6:
                raise ValueError("Invalid removed source interval")
            entry = dict(start=start, end=end, text=removed["text"], words_per_minute=removed["words_per_minute"])
            key = (start, end)
            reason = removed["reason"] if utterance["audio_length"] > 90 else "low_wpm_slice"
            if reason not in ("gt90s_empty_slice", "gt90s_low_wpm_slice", "low_wpm_slice"):
                raise ValueError("Unknown slice repair reason")
            entries = ranges.setdefault((identifier, reason), {})
            if key in entries and entries[key] != entry:
                raise ValueError("Inconsistent slice repeated in both datasets")
            entries[key] = entry
    for (identifier, reason), entries in ranges.items():
        row = repair_row(sources[identifier], reason)
        row["removed_ranges"] = [entries[key] for key in sorted(entries)]
        rows[(identifier, reason)] = row
    directory = root / "_repair"
    directory.mkdir(exist_ok=False)
    counts, seconds = Counter(), Counter()
    removed_seconds = 0
    manifest = directory / "to_fix.jsonl"
    with manifest.open("w") as stream:
        for key in sorted(rows):
            row = rows[key]
            stream.write(encoded(row) + "\n")
            counts[row["reason"]] += 1
            seconds[row["reason"]] += round(row["duration"] * 16000)
            removed_seconds += sum(entry["end"] - entry["start"] for entry in row.get("removed_ranges", []))
    summary = dict(
        release_status="v1a.1",
        rows=len(rows),
        utterances=len({key[0] for key in rows}),
        unique_source_utterances=len({key[0] for key in rows}),
        by_reason={
            reason: dict(
                utterances=counts[reason],
                audio_seconds=seconds[reason] / 16000,
                audio_hours=seconds[reason] / 16000 / 3600,
            )
            for reason in (
                "alignment_empty",
                "alignment_invalid_timestamp",
                "low_wpm_slice",
                "gt90s_empty_slice",
                "gt90s_low_wpm_slice",
                "gt90s_invalid_timestamp",
                "gt90s_over_aligner_limit",
            )
        },
        removed_slice_seconds=removed_seconds,
        sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        counting_scope="按(utt_id,reason)唯一，不按两套数据重复；同一gt90句可同时有空片和低词速片，各占一个原因行；原因小时数为整句，另报真正删片时长",
    )
    (directory / "statistics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (directory / "README.md").write_text("""# CNN 参考文本人工修复

请听完整句音频，补全或纠正当前转写；不要只猜被删片的词，也不要把对齐器输出当作真值。
保留原始记录，另交修订文本和人工备注供复核；本清单不能直接当作训练数据。
每行唯一 (utt_id,reason)，只有一个 reason；两个数据集重复使用同一句不会重复列出。
同一句超过90秒的音频若同时删空片和低词速片，会分两行列出，removed_ranges 分别只列对应片。

## 字段

- utt_id：唯一原句标识；episode_id：节目；cue：原字幕序号；speaker_name：原始说话人姓名。
- audio_path：整句原始 chunk spec，不带 #，可用现有 loader 听整句；duration：整句音频秒数。
- source_start_ms/source_end_ms：该句在原节目中的绝对起止毫秒，不是 chunk 内裁剪坐标。
- text：当前可能不完整或错误的原始参考；words_per_minute：按当前参考空白分词计算的整句词速。
- reason：alignment_empty 为40–90秒句有界对齐后仍有空片；
  alignment_invalid_timestamp 为时间戳仍不合法；low_wpm_slice 为至少一片低于 20 WPM。
- gt90s_empty_slice/gt90s_low_wpm_slice：超过90秒句被删的空片/低于20 WPM片，正常片仍保留。
- gt90s_invalid_timestamp：超过90秒句时间戳不合法而整句删除；gt90s_over_aligner_limit：超过300秒，本次暂不对齐。
- removed_ranges：仅逐片删除的三类原因有，start/end 为相对本句音频开头的秒数，
  text/words_per_minute 为该删除片的原分配文本和词速；其他片可能已保留，也可能全部片都被过滤。

statistics.json 按原因汇总唯一句数和整句小时数；removed_slice_seconds 为实际删片时长。
同一原句可以出现在不同原因组，不能将各组整句小时数相加当作唯一音频小时数。
""")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--alignments", required=True)
    parser.add_argument("--release-dir", required=True)
    parser.add_argument("--expected-gt90-count", type=int, default=6606)
    args = parser.parse_args()
    print(encoded(prepare(args.input_dir, args.alignments, args.release_dir, args.expected_gt90_count)))


if __name__ == "__main__":
    main()
