import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import blobfile as bf

from scripts.e22_hard_segs.analyze import distribution, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selected", nargs="+", required=True)
    parser.add_argument("--generations", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--publish", required=True)
    args = parser.parse_args()
    selected = {row["id"]: row for path in args.selected for row in rows(path)}
    groups = defaultdict(list)
    for path in args.generations:
        for row in rows(path):
            if row["segment_id"] in selected:
                groups[row["segment_id"]].append(row)
    report = {"note": "只做选择后风险审计，不修改候选、阈值、排名或入选清单。", "sources": {}}
    for source in sorted({row["source"] for row in selected.values()}):
        counts = Counter()
        locale_seconds = Counter()
        session_seconds = Counter()
        worst_shares = []
        references = []
        durations = []
        max_wers = []
        for segment, candidate in selected.items():
            if candidate["source"] != source:
                continue
            outputs = groups[segment]
            assert len(outputs) == len({row["uid"] for row in outputs}) == 16
            errors = [row["wer"] for row in outputs]
            mean = statistics.mean(errors)
            squared = [(error - mean) ** 2 for error in errors]
            share = max(squared) / sum(squared) if sum(squared) else 0
            worst_shares.append(share)
            max_wers.append(max(errors))
            reference = outputs[0]["n_ref"]
            references.append(reference)
            duration = candidate["audio_length"]
            durations.append(duration)
            locale_seconds[candidate["locale"] or "未标注"] += duration
            session_seconds[candidate["session_id"]] += duration
            counts["selected"] += 1
            counts["any_rollout_wer_gt_1"] += max(errors) > 1
            counts["any_rollout_wer_gt_2"] += max(errors) > 2
            counts["worst_rollout_variance_share_gt_0_75"] += share > .75
            counts["reference_words_le_10"] += reference <= 10
            counts["duration_seconds_le_10"] += duration <= 10
        report["sources"][source] = {
            "counts": dict(counts),
            "locale_hours": {locale: seconds / 3600 for locale, seconds in locale_seconds.items()},
            "max_seconds_per_session": max(session_seconds.values(), default=0),
            "reference_word_distribution": distribution(references),
            "duration_seconds_distribution": distribution(durations),
            "max_rollout_wer_distribution": distribution(max_wers),
            "worst_rollout_variance_share_distribution": distribution(worst_shares),
        }
    output = Path(args.output)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    with bf.BlobFile(args.publish, "wb") as stream:
        stream.write(output.read_bytes())
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
