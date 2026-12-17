"""Compare paired URGENT corpus/group WER against measured baseline variability."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from recipe.phimm.tools.urgent24_simulate import groups_for, read_meta, write_json


def load_results(path, meta, source=None):
    expected = {row["id"] for row in meta}
    results = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if source and row.get("asr_data_source") != source:
            continue
        detail = row.get("asr_detail", {})
        detail = json.loads(detail) if isinstance(detail, str) else detail
        identifier = detail.get("extra_info", {}).get("id", row.get("id"))
        if identifier not in expected or identifier in results:
            raise ValueError(f"Unknown/duplicate result id: {identifier}")
        for field in ("n_err", "n_ref"):
            value = row.get(field)
            if not isinstance(value, int | float) or not math.isfinite(value) or value < 0 or value != int(value):
                raise ValueError(f"Invalid/missing corpus count {field}: {identifier}")
        results[identifier] = {key: row.get(key) for key in ("n_err", "n_ref", "output", "gts")}
    if set(results) != expected:
        raise ValueError(f"Missing {len(expected - results.keys())} results from {path}")
    return results


def aggregate(results, meta):
    groups = defaultdict(lambda: {"count": 0, "n_err": 0, "n_ref": 0})
    for row in meta:
        result = results[row["id"]]
        for name in groups_for(row):
            groups[name]["count"] += 1
            groups[name]["n_err"] += int(result["n_err"])
            groups[name]["n_ref"] += int(result["n_ref"])
    return {
        name: {**counts, "wer": counts["n_err"] / counts["n_ref"] if counts["n_ref"] else None}
        for name, counts in sorted(groups.items())
    }


def compare(baselines, variants, minimum_count=100):
    if len(baselines) not in (2, 3):
        raise ValueError("Require two identical-output baselines, or three baseline runs")
    reference = baselines[0]["results"]
    for baseline in baselines[1:]:
        for identifier, result in baseline["results"].items():
            if (result["n_ref"], result["gts"]) != (reference[identifier]["n_ref"], reference[identifier]["gts"]):
                raise ValueError(f"Baseline reference changed: {identifier}")
    deterministic = all(baseline["results"] == reference for baseline in baselines[1:])
    if len(baselines) == 2 and not deterministic:
        raise ValueError("Baseline outputs differ; a third run is required")
    for variant in variants.values():
        for identifier, result in variant["results"].items():
            if (result["n_ref"], result["gts"]) != (reference[identifier]["n_ref"], reference[identifier]["gts"]):
                raise ValueError(f"Variant reference changed: {identifier}")
    table = []
    for group, original in baselines[0]["groups"].items():
        values = [baseline["groups"][group]["wer"] for baseline in baselines]
        average = sum(values) / len(values) if all(value is not None for value in values) else None
        noise = max(abs(value / average - 1) for value in values) if average else None
        threshold = max(0.02, noise) if noise is not None else None
        row = {
            "group": group,
            "count": original["count"],
            "A_runs": values,
            "A_mean": average,
            "n": noise,
            "threshold": threshold,
            "hard_gate": original["count"] >= minimum_count and threshold is not None,
            "variants": {},
        }
        for name, variant in variants.items():
            sample = variant["groups"].get(group)
            value = sample["wer"] if sample else None
            deviation = 1 - value / average if average and value is not None else None
            same_count = sample is not None and sample["count"] == original["count"]
            row["variants"][name] = {
                "count": sample["count"] if sample else 0,
                "B": value,
                "deviation_1_minus_B_over_A": deviation,
                "pass": abs(deviation) <= threshold + 1e-12 if same_count and deviation is not None else None,
            }
        table.append(row)
    passed = {
        name: all(row["variants"][name]["pass"] is True for row in table if row["hard_gate"])
        and any(row["hard_gate"] for row in table)
        and all(row["A_mean"] is not None and row["A_mean"] > 0 for row in table if row["count"] >= minimum_count)
        for name in variants
    }
    return {
        "baseline_deterministic": deterministic,
        "minimum_hard_gate_count": minimum_count,
        "passed": passed,
        "groups": table,
    }


def markdown(report):
    def percent(value):
        return f"{100 * value:.4f}%" if value is not None else "未定义"

    lines = [
        "# URGENT24 seed WER 对照",
        "",
        "偏差采用 `1 - B/A_mean`；WER、跑间偏差和阈值均显示为百分比。小样本组只展示，不作为硬门槛。",
        "",
        "| 分组 | A条数 | A各次 | A_mean | n | 阈值 | 版本 | B条数 | B | 1-B/A | 硬门槛 | 判定 |",
        "|---|---:|---|---:|---:|---:|---|---:|---:|---:|---|---|",
    ]
    for row in report["groups"]:
        for name, variant in row["variants"].items():
            verdict = "通过" if variant["pass"] else "未通过/未定义"
            lines.append(
                f"| {row['group']} | {row['count']} | {', '.join(map(percent, row['A_runs']))} | "
                f"{percent(row['A_mean'])} | {percent(row['n'])} | {percent(row['threshold'])} | {name} | "
                f"{variant['count']} | {percent(variant['B'])} | {percent(variant['deviation_1_minus_B_over_A'])} | "
                f"{'是' if row['hard_gate'] else '否'} | {verdict} |"
            )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta", required=True)
    parser.add_argument("--baseline", action="append", required=True)
    parser.add_argument("--baseline-source", default="urgent2024")
    parser.add_argument("--variant", action="append", default=[], help="name=details.jsonl,meta.tsv,source")
    parser.add_argument("--minimum-count", type=int, default=100)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    meta = read_meta(args.meta)
    baselines = []
    for path in args.baseline:
        results = load_results(path, meta, args.baseline_source)
        baselines.append({"results": results, "groups": aggregate(results, meta)})
    variants = {}
    for value in args.variant:
        name, spec = value.split("=", 1)
        path, meta_path, source = spec.split(",")
        if name in variants:
            parser.error(f"Duplicate variant: {name}")
        variant_meta = read_meta(meta_path)
        if {row["id"] for row in variant_meta} != {row["id"] for row in meta}:
            raise ValueError(f"Variant meta ids changed: {name}")
        results = load_results(path, variant_meta, source)
        variants[name] = {"results": results, "groups": aggregate(results, variant_meta)}
    report = compare(baselines, variants, args.minimum_count)
    write_json(args.output, report)
    Path(args.output).with_suffix(".md").write_text(markdown(report))


if __name__ == "__main__":
    main()
