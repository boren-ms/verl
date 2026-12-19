"""为 CNN 参考文本修复导出唯一源句及排除原因。"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from recipe.phimm.tools.prepare_cnn_longform_v1a import encoded, read_rows, source_utterances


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
    for utterance in read_rows(Path(input_dir) / "_excluded/utterances.jsonl"):
        if utterance["audio_length"] <= 90:
            raise ValueError("Expected the finalized gt90s exclusion list")
        row = repair_row(utterance, "gt90s")
        if row["utt_id"] in rows or row["utt_id"] in sources:
            raise ValueError("Duplicate excluded source utterance")
        rows[row["utt_id"]] = row
    if expected_gt90_count is not None and len(rows) != expected_gt90_count:
        raise ValueError("Unexpected gt90s exclusion count")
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
                rows[identifier] = repair_row(sources[identifier], reasons[error])
    if seen != set(sources):
        raise ValueError("Alignment journal does not cover every source long utterance")
    ranges = {}
    for kind in ("session", "chunk60_90"):
        for removed in read_rows(root / kind / "excluded_low_wpm_slices.jsonl"):
            identifier = removed["utt_id"]
            if identifier in rows and rows[identifier]["reason"] != "low_wpm_slice":
                raise ValueError("A source cannot be both wholly rejected and partially retained")
            utterance = sources[identifier]
            start, end = removed["source_offset_start"], removed["source_offset_end"]
            if not 0 <= start < end <= utterance["audio_length"] + 1e-6:
                raise ValueError("Invalid removed source interval")
            entry = dict(start=start, end=end, text=removed["text"], words_per_minute=removed["words_per_minute"])
            key = (start, end)
            entries = ranges.setdefault(identifier, {})
            if key in entries and entries[key] != entry:
                raise ValueError("Inconsistent slice repeated in both datasets")
            entries[key] = entry
    for identifier, entries in ranges.items():
        row = repair_row(sources[identifier], "low_wpm_slice")
        row["removed_ranges"] = [entries[key] for key in sorted(entries)]
        rows[identifier] = row
    directory = root / "_repair"
    directory.mkdir(exist_ok=False)
    counts, seconds = Counter(), Counter()
    removed_seconds = 0
    manifest = directory / "to_fix.jsonl"
    with manifest.open("w") as stream:
        for identifier in sorted(rows):
            row = rows[identifier]
            stream.write(encoded(row) + "\n")
            counts[row["reason"]] += 1
            seconds[row["reason"]] += round(row["duration"] * 16000)
            removed_seconds += sum(entry["end"] - entry["start"] for entry in row.get("removed_ranges", []))
    summary = dict(
        release_status="v1a.1",
        utterances=len(rows),
        by_reason={
            reason: dict(
                utterances=counts[reason],
                audio_seconds=seconds[reason] / 16000,
                audio_hours=seconds[reason] / 16000 / 3600,
            )
            for reason in ("gt90s", "alignment_empty", "alignment_invalid_timestamp", "low_wpm_slice")
        },
        removed_slice_seconds=removed_seconds,
        sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        counting_scope="唯一源句，不按 session/chunk60_90 重复计数；按原因的小时数为整句音频，另报真正删片时长",
    )
    (directory / "statistics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (directory / "README.md").write_text("""# CNN 参考文本人工修复

请听完整句音频，补全或纠正当前转写；不要只猜被删片的词，也不要把对齐器输出当作真值。
保留原始记录，另交修订文本和人工备注供复核；本清单不能直接当作训练数据。
每行唯一 utt_id，只有一个 reason；两个数据集重复使用同一句不会重复列出。

## 字段

- utt_id：唯一原句标识；episode_id：节目；cue：原字幕序号；speaker_name：原始说话人姓名。
- audio_path：整句原始 chunk spec，不带 #，可用现有 loader 听整句；duration：整句音频秒数。
- source_start_ms/source_end_ms：该句在原节目中的绝对起止毫秒，不是 chunk 内裁剪坐标。
- text：当前可能不完整或错误的原始参考；words_per_minute：按当前参考空白分词计算的整句词速。
- reason：gt90s 为超过 90 秒；alignment_empty 为有界对齐后仍有空片；
  alignment_invalid_timestamp 为时间戳仍不合法；low_wpm_slice 为至少一片低于 20 WPM。
- removed_ranges：仅 low_wpm_slice 有，start/end 为相对本句音频开头的秒数，
  text/words_per_minute 为该删除片的原分配文本和词速；其他片可能已保留，也可能全部片都被过滤。

statistics.json 按原因汇总唯一句数和整句小时数；removed_slice_seconds 才是 low_wpm_slice 实际删掉的区间时长，
不能把整句小时数误作删片时长。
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
