"""Evaluate fixed-material seeds using explicit old/new two-sigma gates."""

import argparse
import json
import math
import statistics
from pathlib import Path


def variability_report(comparison, old_names, new_names, minimum_count=100):
    if len(old_names) != 3 or len(new_names) != 3 or len(set(old_names + new_names)) != 6:
        raise ValueError("Require three distinct old and three distinct new seeds")
    rows = []
    for original in comparison["groups"]:
        average = original["A_mean"]
        overall = original["group"] == "overall"
        hard_gate = overall or original["count"] >= minimum_count
        if (
            not isinstance(average, int | float)
            or not math.isfinite(average)
            or average < 0
            or (average == 0 and hard_gate)
        ):
            raise ValueError(f"Invalid baseline: {original['group']}")
        values = {}
        for name in old_names + new_names:
            sample = original["variants"].get(name)
            if sample is None or sample["count"] != original["count"]:
                raise ValueError(f"Missing or unmatched seed: {original['group']}: {name}")
            value = sample["B"]
            if not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid WER: {name}")
            values[name] = value
        old_std = statistics.pstdev(values[name] / average for name in old_names) if average else None
        new_std = statistics.pstdev(values[name] / average for name in new_names) if average else None
        old_threshold = 0.02 if overall else max(0.02, 2 * old_std) if old_std is not None else None
        new_threshold = 0.02 if overall else max(0.02, 2 * new_std) if new_std is not None else None
        rows.append(
            {
                "group": original["group"],
                "count": original["count"],
                "A_mean": average,
                "A_runs": original["A_runs"],
                "hard_gate": hard_gate,
                "old_std_B_over_A": old_std,
                "new_std_B_over_A": new_std,
                "old_threshold": old_threshold,
                "new_threshold": new_threshold,
                "new_range_wer": max(values[name] for name in new_names) - min(values[name] for name in new_names),
                "variants": {
                    name: {
                        "B": values[name],
                        "gain_1_minus_B_over_A": 1 - values[name] / average if average else None,
                        "old_pass": abs(1 - values[name] / average) <= old_threshold + 1e-12 if average else None,
                        "new_pass": abs(1 - values[name] / average) <= new_threshold + 1e-12 if average else None,
                    }
                    for name in new_names
                },
            }
        )
    if not any(row["group"] == "overall" for row in rows) or len({row["group"] for row in rows}) != len(rows):
        raise ValueError("Require unique groups including overall")
    passed = {name: all(row["variants"][name]["new_pass"] for row in rows if row["hard_gate"]) for name in new_names}
    return {
        "std_ddof": 0,
        "minimum_count": minimum_count,
        "old_seeds": old_names,
        "new_seeds": new_names,
        "groups": rows,
        "passed": passed,
        "complete": all(passed.values()),
    }


def markdown(report):
    def percent(value, signed=False):
        if value is None:
            return "未定义"
        return f"{100 * value:+.3f}" if signed else f"{100 * value:.3f}"

    lines = [
        "# 补 WHAM 前后固定素材验收",
        "",
        "std 使用总体标准差（ddof=0）；收益为 1 − B/A。overall 固定 2%，"
        "其余组阈值 max(2%, 2×std(B/A))；不足 100 条只展示。",
        "",
        "| 分组 | 条数 | A % | B seed0/1/2 % | 收益 seed0/1/2 % | 旧/新 std(B/A) % "
        "| 旧/新阈值 % | 旧通过 seed0/1/2 | 新通过 seed0/1/2 |",
        "|---|---:|---:|---|---|---|---|---|---|",
    ]
    for row in report["groups"]:
        samples = [row["variants"][name] for name in report["new_seeds"]]
        wers = " / ".join(f"{100 * sample['B']:.5f}" for sample in samples)
        gains = " / ".join(percent(sample["gain_1_minus_B_over_A"], signed=True) for sample in samples)
        outcomes = [
            " / ".join("通过" if sample[key] else "未过" for sample in samples) if row["hard_gate"] else "仅展示"
            for key in ("old_pass", "new_pass")
        ]
        lines.append(
            f"| {row['group']} | {row['count']} | {100 * row['A_mean']:.5f} | {wers} | {gains} "
            f"| {percent(row['old_std_B_over_A'])} / {percent(row['new_std_B_over_A'])} "
            f"| {percent(row['old_threshold'])} / {percent(row['new_threshold'])} | {outcomes[0]} | {outcomes[1]} |"
        )
    lines.extend(
        ["", "正式判定：" + ("三版全部通过。" if report["complete"] else "未满足三版全部硬门槛，不能按达标收尾。")]
    )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--old-seeds", nargs=3, required=True)
    parser.add_argument("--new-seeds", nargs=3, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = variability_report(json.loads(args.comparison.read_text()), args.old_seeds, args.new_seeds)
    args.output.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    args.output.with_suffix(".md").write_text(markdown(report))


if __name__ == "__main__":
    main()
