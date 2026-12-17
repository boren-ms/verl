import json
from pathlib import Path

import blobfile as bf

from recipe.phimm.tools.urgent24_simulate import read_meta, write_json
from recipe.phimm.tools.urgent24_wer_report import aggregate, load_results

root = Path("/tmp/urgent24_commercial")
prefix = "az://orngwus2cresco/data/boren/data/verl/urgent24_sim/commercial/"
meta = read_meta(Path("/tmp/urgent24_offset_task/meta.tsv"))
holdout = json.loads((root / "holdout.json").read_text())
acceptance = json.loads((root / "acceptance_ghost.json").read_text())
target = root / "results/ghost_noesc_full.jsonl"
bf.copy(prefix + "results/ghost_noesc_full.jsonl", str(target), overwrite=True)
decoded = load_results(target, meta, "urgent2024")
baseline_decoded = load_results(root / "results/A1.jsonl", meta, "urgent2024")
if set(decoded) != set(baseline_decoded):
    raise ValueError("消融与官方基线的ID集合不同")
for identifier, record in decoded.items():
    if any(record[field] != baseline_decoded[identifier][field] for field in ["gts", "n_ref"]):
        raise ValueError("消融与官方基线的reference不符：" + identifier)
report = {
    "formula": "1 − B/A",
    "seed": 0,
    "calibrated_again": False,
    "note": "只做seed0冻结参数消融，不构成三seed验收；threshold沿用方案B三seed主表，仅作参考。",
    "partitions": {},
}
lines = ["# 不含esc50的冻结参数seed0消融", "", report["note"], ""]
for partition in ["test", "dev", "full"]:
    identifiers = set(holdout["partitions"][partition]) if partition != "full" else {row["id"] for row in meta}
    selected = [row for row in meta if row["id"] in identifiers]
    sample = aggregate(decoded, selected)
    rows = []
    lines += [
        "## " + partition,
        "",
        "| 分组 | 条数 | A % | 主方案B seed0 WER % | 主方案收益 % | 去esc50 WER % | "
        "去esc50收益 % | WER变化百分点 | 参考阈值 % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for baseline in acceptance["partitions"][partition]["groups"]:
        group = baseline["group"]
        average = baseline["A"]
        value = sample[group]["wer"]
        gain = 1 - value / average if average else None
        row = {
            "group": group,
            "count": baseline["count"],
            "A": average,
            "B": value,
            "gain_1_minus_B_over_A": gain,
            "main_B_seed0": baseline["B"][0],
            "main_gain_1_minus_B_over_A": baseline["gain_1_minus_B_over_A"][0],
            "wer_delta_percentage_points": 100 * (value - baseline["B"][0]),
            "reference_threshold": baseline["threshold"],
            "hard_gate": baseline["hard_gate"],
        }
        rows.append(row)
        rendered_gain = f"{100 * gain:+.3f}" if gain is not None else "未定义"
        main_gain = row["main_gain_1_minus_B_over_A"]
        rendered_main_gain = f"{100 * main_gain:+.3f}" if main_gain is not None else "未定义"
        threshold_value = baseline["threshold"]
        threshold = f"{100 * threshold_value:.3f}" if threshold_value is not None else "未定义"
        count = row["count"]
        main_value = row["main_B_seed0"]
        delta = row["wer_delta_percentage_points"]
        lines.append(
            f"| {group} | {count} | {100 * average:.5f} | {100 * main_value:.5f} | {rendered_main_gain} | "
            f"{100 * value:.5f} | {rendered_gain} | {delta:+.5f} | {threshold} |"
        )
    report["partitions"][partition] = {"groups": rows}
write_json(root / "acceptance_noesc.json", report)
(root / "acceptance_noesc.md").write_text("\n".join(lines))
for suffix in ["json", "md"]:
    bf.copy(str(root / ("acceptance_noesc." + suffix)), prefix + "acceptance_noesc." + suffix, overwrite=True)
print(
    json.dumps(
        {
            partition: next(row for row in content["groups"] if row["group"] == "overall")
            for partition, content in report["partitions"].items()
        },
        ensure_ascii=False,
    ),
    flush=True,
)
