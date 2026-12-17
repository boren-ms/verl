"""研究线：三次完整评测的训练收益与同checkpoint噪声差距，统一采用1-B/A。"""

import argparse
import json
import math
from pathlib import Path

from reports.ls_urgent_rl100.prepare import now

SOURCES = (
    "ls_test_clean_original", "ls_test_clean_seed0", "ls_test_other_original", "ls_test_other_seed0",
    "urgent2024_clean", "urgent2024", "earnings21", "earnings22", "coraal",
)
PAIRS = (
    ("LS test-clean", "ls_test_clean_original", "ls_test_clean_seed0"),
    ("LS test-other", "ls_test_other_original", "ls_test_other_seed0"),
    ("URGENT24", "urgent2024_clean", "urgent2024"),
)


def gain(before, after):
    if not math.isfinite(before) or not math.isfinite(after) or before <= 0 or after < 0:
        raise ValueError("收益要求有限且严格为正的A，以及非负B")
    return 1 - after / before


def comparison(before, after):
    return f"WER {before * 100:.4f}% → {after * 100:.4f}%（收益 {gain(before, after) * 100:+.2f}%）"


def metric(metrics, source):
    return metrics["val-core/" + source + "/p_err/mean@1"]


def render(checkpoints):
    if set(checkpoints) != {0, 50, 100}:
        raise ValueError("必须有0、50、100三次完整验证，不得将缺失结果写成零")
    lines = ["# 研究线：LS URGENT 100步RL结果", "", "更新时间：" + now(), "", "## 训练收益", "", "A为同一数据集的seed@0，B为相应训练checkpoint。", "", "| 数据集 | step50 | step100 |", "|---|---|---|"]
    for source in SOURCES:
        seed = metric(checkpoints[0], source)
        lines.append("| " + source + " | " + comparison(seed, metric(checkpoints[50], source)) + " | " + comparison(seed, metric(checkpoints[100], source)) + " |")
    lines += ["", "## 噪声差距", "", "每个checkpoint的A为该checkpoint同一数据集的clean，B为noisy；不是训练收益。", "", "| 数据集 | seed@0 | step50 | step100 | 最终WERR≥−10% | 相对seed差距 |", "|---|---|---|---|---|---|"]
    for name, clean, noisy in PAIRS:
        values = [gain(metric(checkpoints[step], clean), metric(checkpoints[step], noisy)) for step in (0, 50, 100)]
        comparisons = [comparison(metric(checkpoints[step], clean), metric(checkpoints[step], noisy)) for step in (0, 50, 100)]
        change = "缩小" if values[-1] > values[0] else "扩大" if values[-1] < values[0] else "不变"
        lines.append("| " + name + " | " + " | ".join(comparisons) + " | " + ("通过" if values[-1] >= -0.1 else "未通过") + " | " + change + " |")
    lines += ["", "注意：若clean退化，也可能让该WERR看似改善；须结合clean训练收益和OpenLong防退化结果判读。", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    checkpoints = {}
    for step in (0, 50, 100):
        receipt = json.loads((arguments.input / (str(step) + ".metrics.json")).read_text())
        if receipt["step"] != step:
            raise ValueError("checkpoint步数不符")
        checkpoints[step] = receipt["metrics"]
    arguments.output.write_text(render(checkpoints))
