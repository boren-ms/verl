import argparse
import hashlib
import json
import statistics
from collections import defaultdict

import blobfile as bf
import numpy as np
from run import GRID, META, PREFIX, ROOT, UPSTREAM, family, group_names, now, upload

from recipe.phimm.tools.urgent24_simulate import read_meta, write_json
from recipe.phimm.tools.urgent24_wer_report import load_results


def load_inputs():
    rows = read_meta(META)
    directory = ROOT / "analysis_inputs"
    directory.mkdir(exist_ok=True, parents=True)
    baselines = []
    references = []
    for name in ["A1", "A2", "A3"] + ["tut_fixed_alloriginal_fft_seed" + str(seed) for seed in range(3)]:
        path = directory / (name + ".jsonl")
        if not path.exists():
            bf.copy(UPSTREAM + "/results/" + path.name, str(path))
        result = load_results(path, rows, "urgent2024")
        (baselines if name.startswith("A") else references).append(result)
    for collection in [*baselines, *references]:
        for row in rows:
            identifier = row["id"]
            if (collection[identifier]["n_ref"], collection[identifier]["gts"]) != (
                baselines[0][identifier]["n_ref"],
                baselines[0][identifier]["gts"],
            ):
                raise ValueError("baseline/reference文本不一致")
    return rows, baselines, references


def sample_result(name, rows, baseline):
    path = ROOT / "results" / (name + ".jsonl")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        bf.copy(PREFIX + "/results/" + path.name, str(path))
    result = load_results(path, rows)
    for row in rows:
        identifier = row["id"]
        if (result[identifier]["n_ref"], result[identifier]["gts"]) != (
            baseline[identifier]["n_ref"],
            baseline[identifier]["gts"],
        ):
            raise ValueError("variant文本不一致")
    return np.array([result[row["id"]]["n_err"] for row in rows], dtype=float)


def masks_for(rows, selected):
    groups = defaultdict(list)
    for index in selected:
        for name in group_names(rows[index]):
            groups[name].append(int(index))
    return {name: np.array(indices, dtype=int) for name, indices in groups.items()}


def summarize(rows, baselines, predictions, selected, formal):
    reference_counts = np.array([baselines[0][row["id"]]["n_ref"] for row in rows], dtype=float)
    baseline_errors = [np.array([result[row["id"]]["n_err"] for row in rows]) for result in baselines]
    groups = []
    for name, indices in sorted(masks_for(rows, selected).items()):
        denominator = float(reference_counts[indices].sum())
        measured = [float(errors[indices].sum() / denominator) for errors in baseline_errors]
        average = statistics.mean(measured)
        wers = [float(errors[indices].sum() / denominator) for errors in predictions]
        gains = [1 - value / average for value in wers] if average else [None] * len(wers)
        std = statistics.pstdev(value / average for value in wers) if average else None
        threshold = (0.02 if name == "overall" or not formal else max(0.02, 2 * std)) if average else None
        groups.append(
            {
                "group": name,
                "count": len(indices),
                "A": average,
                "A_runs": measured,
                "B": wers,
                "gain_1_minus_B_over_A": gains,
                "threshold": threshold,
                "hard_gate": name == "overall" or len(indices) >= 100,
                "passed": [abs(value) <= threshold + 1e-12 if value is not None else None for value in gains],
                "std_B_over_A_ddof0": std,
            }
        )
    return {
        "groups": groups,
        "all_pass": all(all(row["passed"]) for row in groups if row["hard_gate"]),
        "evaluation": "实测正式解码" if formal else "未见折逐句线性插值估计，不等同于新旋钮实测解码",
    }


def fit_offsets(rows, curves, target_errors, selected, late_gain):
    offsets = {}
    predicted = np.zeros(len(rows), dtype=float)
    for name in ["TUT", "DEMAND", "WHAM"]:
        family_indices = np.array([index for index, row in enumerate(rows) if family(row) == name], dtype=int)
        training = np.intersect1d(family_indices, selected)
        if not len(training):
            raise ValueError("训练折缺少noise_family")
        differences = curves[:, training].sum(axis=1) - target_errors[training].sum()
        candidates = list(GRID)
        for index in range(len(GRID) - 1):
            if differences[index] * differences[index + 1] < 0:
                fraction = -differences[index] / (differences[index + 1] - differences[index])
                candidates.append(GRID[index] + fraction * (GRID[index + 1] - GRID[index]))
        offset = min(
            candidates, key=lambda value: (round(abs(float(np.interp(value, GRID, differences))), 9), abs(value), value)
        )
        offsets[name] = float(offset)
        for index in family_indices:
            predicted[index] = np.interp(offset, GRID, curves[:, index])
    return {"offsets": offsets, "late_gain": late_gain}, predicted


def choose(rows, curves_by_late, target_errors, ref_counts, selected):
    options = []
    for late_gain, curves in curves_by_late.items():
        knobs, prediction = fit_offsets(rows, curves, target_errors, selected, late_gain)
        terms = []
        for name, indices in masks_for(rows, selected).items():
            if name != "overall" and len(indices) < 100:
                continue
            target = target_errors[indices].sum()
            if target > 0:
                terms.append(float((prediction[indices].sum() / target - 1) ** 2))
        knobs["training_objective"] = statistics.mean(terms)
        knobs["training_count"] = len(selected)
        options.append((knobs, prediction))
    winner = min(options, key=lambda pair: (round(pair[0]["training_objective"], 12), pair[0]["late_gain"] != 1.0))
    return winner, [pair[0] for pair in options]


def calibrate():
    rows, baselines, references = load_inputs()
    names = ["grid_m3", "grid_m15", "grid_zero", "grid_p15"]
    curves = np.stack([sample_result(name, rows, baselines[0]) for name in names])
    late_probe = sample_result("late07", rows, baselines[0])
    present = np.array([row["rir_uid"] != "none" for row in rows])
    delta = np.where(present, late_probe - curves[1], 0)
    absent_differences = int(np.count_nonzero((late_probe - curves[1])[~present]))
    curves_by_late = {1.0: curves, 0.7: np.maximum(0, curves + delta[None, :])}
    targets = np.mean([[result[row["id"]]["n_err"] for row in rows] for result in baselines], axis=0)
    ref_counts = np.array([baselines[0][row["id"]]["n_ref"] for row in rows])
    folds = json.loads((ROOT / "folds.json").read_text())["folds"]
    all_indices = np.arange(len(rows))
    indices_by_id = {row["id"]: index for index, row in enumerate(rows)}
    out_of_fold = np.full(len(rows), np.nan)
    fold_reports = []
    for fold_number, identifiers in enumerate(folds):
        validation = np.array([indices_by_id[identifier] for identifier in identifiers])
        training = np.setdiff1d(all_indices, validation)
        (knobs, predicted), options = choose(rows, curves_by_late, targets, ref_counts, training)
        out_of_fold[validation] = predicted[validation]
        fold_reports.append(
            {
                "fold": fold_number,
                "knobs": knobs,
                "late_candidates": options,
                "training_ids_sha256": hashlib.sha256(
                    json.dumps(sorted(rows[index]["id"] for index in training)).encode()
                ).hexdigest(),
                "validation": summarize(rows, baselines, [predicted], validation, False),
            }
        )
    if not np.isfinite(out_of_fold).all():
        raise ValueError("OOF覆盖不完整")
    (knobs, predicted), options = choose(rows, curves_by_late, targets, ref_counts, all_indices)
    frozen = {
        "frozen": True,
        "created_pst": now(),
        **knobs,
        "late_candidates": options,
        "fit_scope": "全部1000条，正式三版结果偏乐观；主要看OOF插值估计",
        "preregister_sha256": hashlib.sha256((ROOT / "preregister.json").read_bytes()).hexdigest(),
    }
    write_json(ROOT / "freeze.json", frozen)
    upload(ROOT / "freeze.json")
    grid_report = {}
    for offset, errors in zip(GRID, curves, strict=True):
        grid_report[str(offset)] = summarize(rows, baselines, [errors], all_indices, False)
    report = {
        "created_pst": now(),
        "formula": "1 − B/A",
        "folds": fold_reports,
        "oof": summarize(rows, baselines, [out_of_fold], all_indices, False),
        "freeze": frozen,
        "grid": grid_report,
        "late_probe_absent_rir_asr_count_differences": absent_differences,
        "late_model": "仅一条-1.5dB实测切片，逐句delta加性近似，负错误数截为0；OOF不是实测新旋钮解码",
    }
    write_json(ROOT / "calibration.json", report)
    upload(ROOT / "calibration.json")
    plot_grid(rows, baselines, curves)
    print(
        json.dumps(
            {"freeze": frozen, "oof": next(row for row in report["oof"]["groups"] if row["group"] == "overall")},
            ensure_ascii=False,
        )
    )


def plot_grid(rows, baselines, curves):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for axis, name in zip(axes, ["TUT", "DEMAND", "WHAM"], strict=True):
        selected = np.array([index for index, row in enumerate(rows) if family(row) == name])
        reference = sum(baselines[0][rows[index]["id"]]["n_ref"] for index in selected)
        average = statistics.mean(
            sum(result[rows[index]["id"]]["n_err"] for index in selected) / reference for result in baselines
        )
        wers = curves[:, selected].sum(axis=1) / reference
        axis.plot(GRID, 100 * wers, "o-")
        axis.axhline(100 * average, color="black", linestyle="--", label=f"A={100 * average:.4f}% (gain=0)")
        for offset, wer in zip(GRID, wers, strict=True):
            axis.annotate(
                f"{100 * wer:.3f}%\ngain={100 * (1 - wer / average):+.2f}%",
                (offset, 100 * wer),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=7,
            )
        axis.set_title(name + " (gain = 1 - B/A)")
        axis.set_xlabel("SNR offset (dB)")
        axis.set_ylabel("WER (%)")
        axis.margins(x=0.16, y=0.25)
        axis.legend(fontsize=7)
    path = ROOT / "grid_curves.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    upload(path)


def table(summary):
    lines = ["| 分组 | 条数 | A % | B % | 收益 1 − B/A % | 阈值 % | 通过 |", "|---|---:|---:|---|---|---:|---|"]
    for row in summary["groups"]:
        versions = " / ".join(f"{100 * value:.5f}" for value in row["B"])
        gains = " / ".join(
            f"{100 * value:+.3f}" if value is not None else "A=0未定义" for value in row["gain_1_minus_B_over_A"]
        )
        status = " / ".join("通过" if value else "未过" for value in row["passed"]) if row["hard_gate"] else "仅展示"
        threshold = f"{100 * row['threshold']:.3f}" if row["threshold"] is not None else "—"
        lines.append(
            f"| {row['group']} | {row['count']} | {100 * row['A']:.5f} | {versions} | {gains} "
            f"| {threshold} | {status} |"
        )
    return "\n".join(lines)


def final_report():
    rows, baselines, references = load_inputs()
    predictions = [sample_result("final_seed" + str(seed), rows, baselines[0]) for seed in range(3)]
    summary = summarize(rows, baselines, predictions, np.arange(len(rows)), True)
    reference_predictions = [np.array([result[row["id"]]["n_err"] for row in rows]) for result in references]
    reference_summary = summarize(rows, baselines, reference_predictions, np.arange(len(rows)), True)
    calibration = json.loads((ROOT / "calibration.json").read_text())
    write_json(ROOT / "acceptance.json", {"formal": summary, "item141": reference_summary, "calibration": calibration})
    upload(ROOT / "acceptance.json")
    lines = [
        "# URGENT24 公开可商用素材第二轮：按noise_family校准与交叉验证",
        "",
        "报告时间：" + now() + "（PST）。base commit：`b7d756af79980fb8d7969a1ac0ba2324005e6fe3`。",
        "",
        "## 边界与预注册",
        "",
        "素材沿用上一轮方案A：FSD50K CC0/CC BY与BUT，噪声489条，RIR为BUT与pyroomacoustics合成；许可和署名见父级归档。"
        "URGENT24自身的clean/noisy/meta仅作评测参考，不构成公开商用训练语料。未使用ghost、esc50或其他NC替代素材。",
        "",
        "收益全部为1 − B/A，A为官方noisy相同句子上三次解码的corpus WER均值；没有把逐句WER取平均。"
        "按退化×有无RIR×fs×noise_family分3折，折和优化规则在首次GPU解码前固定。",
        "",
        "四网格为−3/−1.5/0/+1.5dB、seed0固定素材分配；额外late0.7只在−1.5dB实测一次。"
        "late0.7的其他SNR通过逐句错误数delta加性近似，非二维实测；插值后的负错误数截到0。"
        "无RIR句子的late效应严格置0，额外解码中的ASR计数波动另记。",
        "",
        "每个训练折独立拟合三个family偏移和late选择，不读取验证折错误来选旋钮；不按WER逐句选素材。"
        "各family以目标错误数零点或最接近端点拟合，late以训练硬门槛组相对偏差平方均值选择。",
        "",
        "## 网格曲线",
        "",
        "![网格曲线](grid_curves.png)",
        "",
    ]
    for offset in GRID:
        lines += ["### 全局偏移 " + str(offset) + " dB（实测）", "", table(calibration["grid"][str(offset)]), ""]
    lines += [
        "## 三折未见数据：插值估计",
        "",
        "**主要泛化结论以合并OOF偏差为准，但它是未见折上的逐句插值估计，并非每折旋钮重新真实解码。**"
        "±2%仅作OOF偏差参照，不假冒三seed组间方差门槛。",
        "",
    ]
    for fold in calibration["folds"]:
        lines += [
            "### fold " + str(fold["fold"]),
            "",
            "训练拟合：`" + json.dumps(fold["knobs"], ensure_ascii=False) + "`。",
            "",
            table(fold["validation"]),
            "",
        ]
    lines += [
        "### 合并OOF",
        "",
        table(calibration["oof"]),
        "",
        "## 最终冻结旋钮",
        "",
        "```json",
        json.dumps(calibration["freeze"], ensure_ascii=False, indent=2),
        "```",
        "",
        "## 正式三版：真实解码",
        "",
        "**参数在全部1000条上拟合，因此本节是偏乐观的重代入结果，不能替代OOF未见数据偏差。冻结后未按正式结果改参。**",
        "",
        table(summary),
        "",
        "三版全部硬门槛：" + ("通过" if summary["all_pass"] else "未通过") + "。",
        "",
        "## item141非商业素材参考",
        "",
        "身份为`tut_fixed_alloriginal_fft_seed0/1/2.jsonl`，不是补齐WHAM前的旧版本。",
        "",
        table(reference_summary),
        "",
        "## 插值限制",
        "",
        "ASR的错误数对SNR不保证单调或线性；只有seed0网格、单个late切片，且素材seed跨版变化。"
        "OOF去除了拟合时的句子重用，但不能消除插值模型误差、晚混响交互误差或跨seed偏差。",
        "",
        "## 资源与交付",
        "",
        "资源账见`resource_accounting.json`，总预算8 GPU h，从本轮resume起按8卡墙钟计费，含启动空档失败。"
        "方案B只在A完成后足够运行同一完整流程且保留停机余量时启动；未完成的B不冒称已经验证。",
        "",
        "代码、预注册、fold、freeze、plan、渲染SHA、原始结果与本报告归档在`commercial/r2/`。",
    ]
    path = ROOT / "report.md"
    path.write_text("\n".join(lines) + "\n")
    upload(path)
    print(
        json.dumps(
            {
                "formal_overall": next(row for row in summary["groups"] if row["group"] == "overall"),
                "formal_all_pass": summary["all_pass"],
                "oof_overall": next(row for row in calibration["oof"]["groups"] if row["group"] == "overall"),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["calibrate", "report"])
    args = parser.parse_args()
    calibrate() if args.action == "calibrate" else final_report()
