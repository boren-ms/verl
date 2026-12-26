"""核验R4真实seed格式，并按来源审计参考标注记号；单CPU运行。"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from e1_reference import MARKER, convert, remove_markers
from vibevoice_asr.meeting_eval import QwenNormalizer
from vibevoice_asr.moss.transcript_parser import parse_transcript

FORMAT = re.compile(r"(\[\d+(?:\.\d+)?\])(\s*)(\[S\d+\])(\s*)")


def main(args):
    rows = {row["id"]: row for row in map(json.loads, args.data.read_text().splitlines())}
    seed = [json.loads(line) for line in args.seed.read_text().splitlines()]
    normalizers = {
        source: QwenNormalizer(str(args.qwen_eval), "en" if source == "ami_train" else "zh", source != "ami_train")
        for source in {row["source"] for row in rows.values()}
    }
    markers, examples, norm_changes = defaultdict(Counter), {}, []
    lexical_items = Counter()
    for row in rows.values():
        normalize = normalizers[row["source"]]
        for item in row["segments"]:
            lexical_items[row["source"]] += 1
            text = item["text"]
            found = MARKER.findall(text)
            if not found:
                continue
            markers[row["source"]].update(found)
            for marker in found:
                examples.setdefault((row["source"], marker), text)
            cleaned = remove_markers(text)
            before, after = normalize(text), normalize(cleaned)
            if before != after:
                norm_changes.append(
                    {
                        "id": row["id"],
                        "raw": text,
                        "clean": cleaned,
                        "normalizer_before": before,
                        "normalizer_after": after,
                    }
                )
    formats, timestamps, labels, ordering, seed_markers = (
        Counter(),
        Counter(),
        Counter(),
        Counter(),
        defaultdict(Counter),
    )
    pairs = []
    per_source_spacing, between_segments = defaultdict(Counter), defaultdict(Counter)
    for candidate in seed:
        identifier, raw = candidate["id"], candidate["raw"]
        if identifier not in rows:
            raise ValueError(f"R4 window missing from frozen train: {identifier}")
        source = rows[identifier]["source"]
        for timestamp, space1, speaker, space2 in FORMAT.findall(raw):
            formats[repr((space1, space2))] += 1
            per_source_spacing[source][repr((space1, space2))] += 1
            timestamps[str(len(timestamp.split(".")[-1][:-1])) if "." in timestamp else "integer"] += 1
            labels[speaker] += 1
        parsed = parse_transcript(raw)
        between_segments[source].update(re.findall(r"\[\d+\.\d+\](\s*)\[\d+\.\d+\]", raw))
        for segment in parsed:
            seed_markers[source].update(MARKER.findall(segment.text))
        unique = list(dict.fromkeys(segment.speaker for segment in parsed))
        ordering[str(unique == [f"S{index + 1:02d}" for index in range(len(unique))])] += 1
        target, _ = convert(rows[identifier])
        pairs.append({"id": identifier, "source": source, "seed_raw": raw, "target": target})
    result = {
        "seed_windows": len(seed),
        "seed_by_source": dict(Counter(rows[s["id"]]["source"] for s in seed)),
        "seed_bracket_spacing": dict(formats),
        "seed_timestamp_decimal_places": dict(timestamps),
        "seed_spacing_by_source": {key: dict(value) for key, value in per_source_spacing.items()},
        "seed_between_segment_spaces_by_source": {key: dict(value) for key, value in between_segments.items()},
        "seed_speaker_labels": dict(labels),
        "seed_first_occurrence_numbering": dict(ordering),
        "seed_markers": {key: dict(value) for key, value in seed_markers.items()},
        "reference_items_by_source": dict(lexical_items),
        "reference_markers": {key: dict(value) for key, value in markers.items()},
        "marker_examples": [{"source": key[0], "marker": key[1], "text": value} for key, value in examples.items()],
        "normalizer_changes": norm_changes,
        "rule": (
            "去&/@/*及事件标记，保留seed也会输出的AMI拼读下划线；保留正常标点和大小写。"
            "AMI在speaker后一个空格，段间不加空格，采用seed逐字段最多的实际写法；"
            "中文无额外空格。小数两位、S01按首次出现。"
        ),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "style-audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    (args.output / "r4-matched-pairs.json").write_text(json.dumps(pairs, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {key: value for key, value in result.items() if key not in ("marker_examples", "normalizer_changes")},
            ensure_ascii=False,
        )
    )
    print("NORMALIZER_CHANGES", len(norm_changes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--qwen-eval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
