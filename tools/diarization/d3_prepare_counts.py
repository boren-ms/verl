"""按冻结 600s/min-tail 口径制作 D3 人数清单，不解码音频。"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from vibevoice_asr.moss.format import window_plan
from vibevoice_asr.moss.speaker_count_prompt import count_speakers


def prepare(manifest, reference, output):
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    words = defaultdict(list)
    for item in json.loads(reference.read_text()):
        words[item["session_id"]].append(
            (float(item["start_time"]), float(item["end_time"]), item["speaker"], item["words"])
        )
    if set(words) != {row["id"] for row in rows}:
        raise ValueError("Reference and audio manifest session coverage differ")
    counts, histogram, minus_excluded, zero_excluded = {}, Counter(), [], []
    for row in rows:
        plan = window_plan(row["duration"], 600, 300)
        items = []
        for index, (offset, length) in enumerate(plan):
            count = count_speakers(words[row["id"]], offset, length)
            histogram[count] += 1
            items.append({"index": index, "offset": offset, "length": length, "speakers": count})
        counts[row["id"]] = items
        if any(item["speakers"] <= 1 for item in items):
            minus_excluded.append(row["id"])
        if any(item["speakers"] == 0 for item in items):
            zero_excluded.append(row["id"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "counts.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2) + "\n")
    (output / "minus-eligible.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows if row["id"] not in minus_excluded)
    )
    audit = {
        "dataset": manifest.stem,
        "sessions": len(rows),
        "windows": sum(histogram.values()),
        "K_histogram": dict(sorted(histogram.items())),
        "K1_windows": histogram[1],
        "K0_windows": histogram[0],
        "minus_excluded_sessions": minus_excluded,
        "true_count_excluded_sessions": zero_excluded,
        "minus_comparison": "仅比较所有窗 K>=2 的共同 session，seed 同范围配对；不以不完整 session 代替 M2。",
    }
    (output / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(audit, ensure_ascii=False), flush=True)
    if zero_excluded:
        raise ValueError("发现 K=0 输入窗，先报明覆盖并制定规则，不能静默改 prompt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.manifest, args.reference, args.output)
