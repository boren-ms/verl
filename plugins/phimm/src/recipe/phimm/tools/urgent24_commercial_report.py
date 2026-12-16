"""Report three frozen commercial seeds on the preregistered dev/test split."""

import argparse
import json
import statistics
from pathlib import Path

from recipe.phimm.tools.urgent24_simulate import read_meta, write_json
from recipe.phimm.tools.urgent24_wer_report import aggregate, load_results


def report_partitions(meta, baselines, variants, holdout, references=None):
    if len(baselines) != 3 or len(variants) != 3:
        raise ValueError("Exactly three official baseline runs and three frozen variants are required")
    expected = {row["id"] for row in meta}
    dev, test = (set(holdout["partitions"][key]) for key in ["dev", "test"])
    if dev & test or dev | test != expected or len(dev) != len(test):
        raise ValueError("Holdout must be a complete disjoint balanced split")
    for results in baselines + variants + (references or []):
        if set(results) != expected:
            raise ValueError("Missing or extra decoded utterances")
        for identifier in expected:
            for field in ["n_ref", "gts"]:
                if results[identifier][field] != baselines[0][identifier][field]:
                    raise ValueError("Decoded references changed")
    partitions = {}
    for name, identifiers in [("test", test), ("dev", dev), ("full", expected)]:
        selected = [row for row in meta if row["id"] in identifiers]
        official = [aggregate(results, selected) for results in baselines]
        samples = [aggregate(results, selected) for results in variants]
        reference_samples = [aggregate(results, selected) for results in references] if references else []
        rows = []
        for group, first in official[0].items():
            values = [result[group]["wer"] for result in official]
            average = 0.0904467 if name == "full" and group == "overall" else statistics.mean(values)
            hard_gate = group == "overall" or first["count"] >= 100
            if average <= 0 and hard_gate:
                raise ValueError("Positive baseline WER is required")
            wers = [result[group]["wer"] for result in samples]
            deviation_std = statistics.pstdev(value / average for value in wers) if average else None
            threshold = (0.02 if group == "overall" else max(0.02, 2 * deviation_std)) if average else None
            gains = [1 - value / average if average else None for value in wers]
            rows.append(
                {
                    "group": group,
                    "count": first["count"],
                    "A": average,
                    "A_runs": values,
                    "B": wers,
                    "gain_1_minus_B_over_A": gains,
                    "std_B_over_A_ddof0": deviation_std,
                    "threshold": threshold,
                    "hard_gate": hard_gate,
                    "passed": [abs(value) <= threshold + 1e-12 if value is not None else None for value in gains],
                    "reference_141_B": [result[group]["wer"] for result in reference_samples],
                    "reference_141_gain_1_minus_B_over_A": [
                        1 - result[group]["wer"] / average if average else None for result in reference_samples
                    ],
                }
            )
        partitions[name] = {
            "groups": rows,
            "all_seeds_pass": all(all(row["passed"]) for row in rows if row["hard_gate"]),
        }
    return {
        "formula": "1 − B/A",
        "full_overall_A": 0.0904467,
        "std_ddof": 0,
        "primary_partition": "test",
        "holdout_sha256": holdout["sha256"],
        "partitions": partitions,
    }


def markdown(report):
    lines = [
        "# 商用替代素材三版验收",
        "",
        "收益统一为 1 − B/A；以 test 半为主。全量 overall A 固定9.04467%；"
        "其他 A 均为官方 noisy 对应分区/分组的三次均值。std 使用 ddof=0，不足100条的非 overall 组仅展示。",
        "",
    ]
    for partition, summary in report["partitions"].items():
        lines += [
            f"## {partition}",
            "",
            "| 分组 | 条数 | A % | B seed0/1/2 % | 收益 seed0/1/2 % | 阈值 % | 通过 seed0/1/2 |",
            "|---|---:|---:|---|---|---:|---|",
        ]
        for row in summary["groups"]:
            wers = " / ".join(f"{100 * value:.5f}" for value in row["B"])
            gains = " / ".join(
                f"{100 * value:+.3f}" if value is not None else "未定义(A=0)" for value in row["gain_1_minus_B_over_A"]
            )
            passed = (
                " / ".join("通过" if value else "未过" for value in row["passed"]) if row["hard_gate"] else "仅展示"
            )
            threshold = f"{100 * row['threshold']:.3f}" if row["threshold"] is not None else "未定义"
            lines.append(
                f"| {row['group']} | {row['count']} | {100 * row['A']:.5f} | {wers} | {gains} "
                f"| {threshold} | {passed} |"
            )
            if row["reference_141_B"] and row["group"] == "overall":
                reference_wers = " / ".join(f"{100 * value:.5f}" for value in row["reference_141_B"])
                reference_gains = " / ".join(
                    f"{100 * value:+.3f}" for value in row["reference_141_gain_1_minus_B_over_A"]
                )
                lines.append(
                    f"| item141 非商业参考 | {row['count']} | {100 * row['A']:.5f} | {reference_wers} "
                    f"| {reference_gains} | — | 不作本轮结论 |"
                )
        lines += ["", "三版全部硬门槛：" + ("通过。" if summary["all_seeds_pass"] else "未通过。"), ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--baseline", nargs=3, type=Path, required=True)
    parser.add_argument("--variants", nargs=3, type=Path, required=True)
    parser.add_argument("--references", nargs=3, type=Path)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frozen = json.loads(args.freeze.read_text())
    if frozen.get("frozen") is not True:
        raise ValueError("Calibration must be frozen before inspecting test results")
    meta = read_meta(args.meta)
    results = report_partitions(
        meta,
        [load_results(path, meta, "urgent2024") for path in args.baseline],
        [load_results(path, meta, "urgent2024") for path in args.variants],
        json.loads(args.holdout.read_text()),
        [load_results(path, meta, "urgent2024") for path in args.references] if args.references else None,
    )
    results["freeze"] = frozen
    write_json(args.output.with_suffix(".json"), results)
    args.output.with_suffix(".md").write_text(markdown(results))


if __name__ == "__main__":
    main()
