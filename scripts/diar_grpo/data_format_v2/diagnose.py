"""Summarize controlled regression variants without changing scoring tolerances."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    affected = defaultdict(list)
    counts = defaultdict(Counter)
    maximum = defaultdict(float)
    reward_deltas = defaultdict(lambda: defaultdict(float))
    window_counts = Counter()
    with open(args.input) as stream:
        for line in stream:
            row = json.loads(line)
            source = row["id"].split(":")[0]
            window_counts[source] += 1
            variants = row["diagnostic_variants"]
            comparisons = {
                "engine": (row["old"], variants["legacy_reference_new_engine"], "score"),
                "coordinate_rounding": (row["old"], variants["legacy_reference_relative"], "der"),
                "reference_time_precision": (
                    variants["new_reference_absolute_legacy_tokens"],
                    variants["new_reference_rttm_quantized"],
                    "der",
                ),
                "gap_inclusive_boundary": (
                    variants["full_session_quantized_strict_gap"],
                    variants["full_session_quantized_inclusive_gap"],
                    "der",
                ),
                "limited_boundary_context": (
                    variants["full_session_quantized_inclusive_gap"],
                    variants["new_reference_rttm_quantized"],
                    "der",
                ),
                "chinese_character_tokenization": (
                    variants["new_reference_relative_legacy_tokens"],
                    row["new"],
                    "cpwer",
                ),
            }
            for label, (before, after, metric) in comparisons.items():
                reward_deltas[label][source] += after["score"] - before["score"]
                difference = abs(after[metric] - before[metric])
                if difference > 1e-12:
                    affected[label].append(
                        {
                            "id": row["id"],
                            "window": row["window"],
                            "metric": metric,
                            "before": before[metric],
                            "after": after[metric],
                        }
                    )
                    counts[label][source] += 1
                    maximum[label] = max(maximum[label], difference)
    result = {
        "absolute_tolerance": 1e-12,
        "counts": dict(counts),
        "maximum_difference": dict(maximum),
        "affected_windows": dict(affected),
        "window_counts": dict(window_counts),
        "reward_mean_effects": {
            label: {
                "overall": sum(deltas.values()) / sum(window_counts.values()),
                "by_source": {source: delta / window_counts[source] for source, delta in deltas.items()},
            }
            for label, deltas in reward_deltas.items()
        },
    }
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "affected_windows"}, ensure_ascii=False))
    for label in ("coordinate_rounding", "limited_boundary_context"):
        print(label, json.dumps(affected[label], ensure_ascii=False))


if __name__ == "__main__":
    main()
