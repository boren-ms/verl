"""按逐句错误计数生成中文 WERR 对照，拒绝缺句或重复结果。"""

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from recipe.phimm.tools.ls_urgent_simulate import effective_augmentation
from recipe.phimm.tools.urgent24_simulate import augmentation_parameters, read_meta, write_json

BASE = "92f3588e2d2b17c0b35c0fa30d48d7e4e77452d3"


def load_details(path, source):
    result = {}
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        if row.get("asr_data_source") != source:
            continue
        detail = row["asr_detail"]
        if isinstance(detail, str):
            detail = json.loads(detail)
        identifier = str(detail["extra_info"]["id"])
        if identifier in result:
            raise ValueError(f"重复逐句结果: {source}/{identifier}")
        if not all(isinstance(row[field], int) and row[field] >= 0 for field in ("n_err", "n_ref")):
            raise ValueError(f"无效逐句计数: {identifier}")
        result[identifier] = row
    if not result:
        raise ValueError(f"无结果: {source}")
    return result


def compare(clean_runs, noisy_runs, identifiers):
    identifiers = list(identifiers)
    if not identifiers:
        return {"count": 0, "A_clean": None, "B_noisy": None, "WERR": None}
    first = clean_runs[0]
    for collection in clean_runs + noisy_runs:
        for identifier in identifiers:
            if (collection[identifier]["n_ref"], collection[identifier]["gts"]) != (
                first[identifier]["n_ref"],
                first[identifier]["gts"],
            ):
                raise ValueError(f"配对文本或词数不同: {identifier}")
    denominator = sum(first[key]["n_ref"] for key in identifiers)
    if denominator <= 0:
        raise ValueError("空reference")
    clean = [sum(run[key]["n_err"] for key in identifiers) / denominator for run in clean_runs]
    noisy = [sum(run[key]["n_err"] for key in identifiers) / denominator for run in noisy_runs]
    baseline, degraded = sum(clean) / len(clean), sum(noisy) / len(noisy)
    return {
        "count": len(identifiers),
        "n_ref": denominator,
        "A_clean": baseline,
        "B_noisy": degraded,
        "clean_runs": clean,
        "noisy_runs": noisy,
        "WERR": 1 - degraded / baseline if baseline else None,
    }


def group_name(kind, rir):
    return ("bandwidth" if kind == "bandwidth_limitation" else kind) + "/rir_" + ("yes" if rir else "no")


def official_groups(meta, mapped=False):
    groups = defaultdict(list)
    for row in meta:
        kind = (
            effective_augmentation(row, 16000)
            if mapped
            else augmentation_parameters(row["augmentation"], int(row["fs"]))
        )["kind"]
        groups[group_name(kind, row["rir_uid"] != "none")].append(row["id"])
        groups["overall"].append(row["id"])
    return groups


def ls_groups(plans, donor=False):
    groups = defaultdict(list)
    for row in plans:
        kind = (
            augmentation_parameters(row["donor_augmentation"], row["donor_fs"])["kind"]
            if donor
            else row["augmentation"]["kind"]
        )
        groups[group_name(kind, row["rir_uid"] != "none")].append(row["id"])
        groups["overall"].append(row["id"])
    return groups


def percent(value):
    return "未定义" if value is None else f"{100 * value:.4f}"


def write_pending(root, output, urgent, target, lower, upper):
    stopped = (root / "admission_deadline_reached.json").exists()
    clock = json.loads((root / "gpu_clock.json").read_text()) if (root / "gpu_clock.json").exists() else {}
    charged = clock.get("gpu_hours_upper_bound", clock.get("prior_gpu_hours_upper_bound", 0))
    current_allocation = clock.get("allocation_start_unix") is not None
    round_closed = clock.get("end_unix") is not None
    state_note = (
        "本轮已结束，尚无完整逐句结果，资源回收证据见pool_final_paused.json。"
        if round_closed
        else "已获资源，本轮尚无完整逐句结果。"
        if current_allocation
        else "正常等待调度，0pods。"
    )
    status = (
        "截止未获GPU，LS未完成有效解码"
        if stopped
        else "本轮GPU已回收，LS未完成有效解码"
        if round_closed
        else "GPU运行中，LS未完成有效解码"
        if current_allocation
        else "等待GPU，LS未完成有效解码"
    )
    resource_note = (
        "2026-12-16 23:00 PST截止时仍未获得GPU，本轮LS解码未做，后续由协调者安排。"
        "暂停证据见pool_deadline_paused.json；该文件存在才代表已经核验Paused/0pods。"
        if stopped
        else "专用pool `seed-s3v2-enus-n1-critical` 本轮已结束；资源回收证据见pool_final_paused.json。"
        "尚无完整逐句结果，后续解码需要协调者另行安排资源和预算，本轮不再恢复。"
        if round_closed
        else "专用pool `seed-s3v2-enus-n1-critical` 当前"
        + state_note
        + "已安装2026-12-16 23:00 PST截止保护：届时仍未获GPU则暂停核验并交回；"
        "已获GPU则继续原预算内解码。完成ETA取决于调度、模型启动及实测解码速度；"
        "剩余预算不足时停止并报告未完成，不延长4 GPU h上限。"
    )
    lines = [
        "# LibriSpeech URGENT 模拟，第1步阶段报告",
        "",
        "**状态：CPU、素材核验及估算已完成；LS未完成有效解码，不能判断一致性。**",
        "",
        f"报告时间：{datetime.now(ZoneInfo('America/Los_Angeles')).isoformat()}（PST）。",
        f"base commit：`{BASE}`；代码分支：`exp/ls-urgent-sim`，已推送实现提交`c4c49d4a`，未开PR。",
        "",
        resource_note,
        f"已入账{charged:.6f} GPU h，0pods等待不增计费；同一账本累计上限4 GPU h。"
        "资源状态和计费以gpu_clock.json及pool状态证据为准，未操作其他pool。",
        "",
        "## 已有URGENT基准",
        "",
        "所有WER由逐句n_err/n_ref总和计算。收益WERR = 1 − B/A，A为同一数据集、同组句子的clean，B为noisy。"
        "clean复用A1/A2，noisy复用A1/A2/A3，未重跑URGENT。",
        f"主判定采用主人给定数值：WERR_U = 1 − 9.0447/4.0766 = {percent(target)}%。"
        f"LS两seed均须落在[{percent(lower)}%, {percent(upper)}%]；两个test split分别判定。",
        "",
        "| 分组 | 条数 | A clean WER % | B noisy WER % | 收益 WERR % |",
        "|---|---:|---:|---:|---:|",
    ]
    for group, row in sorted(urgent.items()):
        lines.append(
            f"| {group} | {row['count']} | {percent(row['A_clean'])} | "
            f"{percent(row['B_noisy'])} | {percent(row['WERR'])} |"
        )
    lines += [
        "",
        "| LS数据 | seed | A原始clean WER | B模拟noisy WER | 收益WERR = 1 − B/A | 与URGENT差pp | 一致性 |",
        "|---|---:|---|---|---|---|---|",
    ]
    for split in ("test-clean", "test-other"):
        for seed in (0, 1):
            lines.append(f"| {split} | {seed} | 待完整解码 | 待完整解码 | 无法计算 | 无法计算 | 未判定 |")
    lines += [
        "",
        "## 已完成的数据与核验",
        "",
        "四个split各生成seed0/1。全部音频逐文件头核验为16k、mono、PCM16，"
        "条数和时长均与清单一致；50条探针与正式渲染SHA256逐字节相同。"
        "213条噪声文件哈希与归档一致：76 CC0、79 CC BY 3.0、58 BUT CC BY 4.0。"
        "逐条许可、署名、RIR映射、冻结旋钮及音频已归档。",
        "",
        "LS为干声，直接卷积完整可商用RIR，不走λ逆。early RIR reference只用于诊断，"
        "原始LS clean才是WER分母。按seed+稳定id整组抽取URGENT meta donor；"
        "16k下仅低于16k的带宽目标生效，其他目标归入none。",
        "",
        "| 数据 | 条数 | 原donor none/bandwidth/clipping % | 实际 none/bandwidth/clipping % | 有RIR % |",
        "|---|---:|---|---|---:|",
        "| URGENT | 1000 | 31.4/33.9/34.7 | 31.4/33.9/34.7 | 17.4 |",
    ]
    for path in sorted((root / "renders").glob("*/audit.json")):
        row = json.loads(path.read_text())
        percentages = []
        for key in ("donor_types", "effective_types"):
            percentages.append(
                "/".join(
                    f"{100 * row[key].get(kind, 0) / row['count']:.3f}"
                    for kind in ("none", "bandwidth_limitation", "clipping")
                )
            )
        lines.append(
            f"| {path.parent.name} | {row['count']} | {percentages[0]} | "
            f"{percentages[1]} | {100 * row['rir_count'] / row['count']:.3f} |"
        )
    for filename in ("signals.md", "estimates.md"):
        lines += ["", (root / filename).read_text()]
    lines += [
        "",
        "## 验证与待办",
        "",
        "远程模拟器回归115 passed、0 skipped；新增工具和配对WERR测试本地5 passed，截止保护测试1 passed。"
        "适用pre-commit检查通过；全库既有check-docs-time-info、check-license、"
        "validate-structure、check-naming-conventions失败，保留原始日志并在定向提交中跳过，未改无关文件。",
        "",
        "待办：获得专用GPU后完成16,677条greedy解码，严格配对LS组内clean，补充LS与URGENT WERR并列、"
        "差值百分点及两seed一致性结论；保存结果并核验pool Paused。第2步仅估算，未执行。",
        "",
        "归档：`az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/step1/`。",
    ]
    recovery = root / "recovery_note.md"
    if recovery.exists():
        lines += ["", recovery.read_text()]
    output.write_text("\n".join(lines) + "\n")
    return status


def generate(root, output, allow_pending=False):
    meta = read_meta(root / "official_meta.tsv")
    official = root / "official"
    clean = [load_details(official / f"A{number}.jsonl", "urgent2024_clean") for number in (1, 2)]
    noisy = [load_details(official / f"A{number}.jsonl", "urgent2024") for number in (1, 2, 3)]
    expected = {row["id"] for row in meta}
    if any(set(run) != expected for run in clean + noisy):
        raise ValueError("官方结果覆盖不完整")
    urgent = {group: compare(clean, noisy, ids) for group, ids in official_groups(meta).items()}
    urgent_mapped = {group: compare(clean, noisy, ids) for group, ids in official_groups(meta, True).items()}
    # 主人给定的四舍五入数值用于最终主门槛，逐条精确值并列保留。
    target = 1 - 9.0447 / ((4.0658 + 4.0874) / 2)
    lower, upper = sorted((target * 1.15, target * 0.85))
    details = root / "results.jsonl"
    if not details.exists() and allow_pending:
        pending_status = write_pending(root, output, urgent, target, lower, upper)
        write_json(
            output.with_suffix(".json"),
            {
                "status": pending_status,
                "URGENT": urgent,
                "WERR_U_preregistered": target,
            },
        )
        return
    summaries = {}
    for split in ("test-clean", "test-other"):
        label = "ls_" + split.replace("-", "_")
        original = load_details(details, label + "_original")
        for seed in (0, 1):
            name = split + "_seed" + str(seed)
            plans = json.loads((root / "renders" / name / "plan.json").read_text())
            simulation = load_details(details, label + "_seed" + str(seed))
            ids = {row["id"] for row in plans}
            if set(original) != ids or set(simulation) != ids:
                raise ValueError(f"覆盖不完整: {name}")
            panels = {}
            for panel, groups in (("实际生效类型", ls_groups(plans)), ("原donor类型", ls_groups(plans, True))):
                panels[panel] = {}
                for group, identifiers in groups.items():
                    result = compare([original], [simulation], identifiers)
                    reference = urgent.get(group)
                    result["WERR_U"] = reference["WERR"] if reference else None
                    result["delta_pp"] = (
                        100 * (result["WERR"] - reference["WERR"])
                        if reference and reference["WERR"] is not None and result["WERR"] is not None
                        else None
                    )
                    panels[panel][group] = result
            measured = panels["实际生效类型"]["overall"]["WERR"]
            summaries[name] = {
                "panels": panels,
                "pass": abs(measured / target - 1) <= 0.15,
                "relative_deviation": abs(measured / target - 1),
                "delta_pp": 100 * (measured - target),
            }
    report = {
        "base_commit": BASE,
        "created_pst": datetime.now(ZoneInfo("America/Los_Angeles")).isoformat(),
        "WERR_U_preregistered": target,
        "acceptance_interval": [lower, upper],
        "URGENT": urgent,
        "URGENT_16k_effective_regrouped": urgent_mapped,
        "LS": summaries,
    }
    write_json(output.with_suffix(".json"), report)
    lines = [
        "# LibriSpeech URGENT 可商用模拟，第1步",
        "",
        f"报告时间：{report['created_pst']}（PST）。",
        f"base commit：`{BASE}`；模拟器移植自 `79d1f782c5bc75463fa6fbe293f792f98e4d4e1f`。",
        "",
        "所有 WER 由逐句 n_err / n_ref 的总和计算；WERR（收益）= 1 − B/A，"
        "A 为同一数据集、同一分组句子的原始 clean WER，B 为 noisy WER。负数表示退化。",
        "官方 clean 复用 A1/A2，noisy 复用 A1/A2/A3，先分别计算 corpus WER 再取运行均值；没有重跑 URGENT。",
        f"主人指定主参考 WERR_U = 1 − 9.0447 / 4.0766 = {percent(target)}%。"
        f"通过区间 [{percent(lower)}%, {percent(upper)}%]，按精确公式判定；两个seed均须通过。",
        "",
        "| 数据 | 版本 | A clean WER % | B noisy WER % | 收益 WERR % | URGENT WERR % | 差 pp | 通过 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for name, result in summaries.items():
        overall = result["panels"]["实际生效类型"]["overall"]
        lines.append(
            f"| {name.rsplit('_', 1)[0]} | {name.rsplit('_', 1)[1]} | {percent(overall['A_clean'])} | "
            f"{percent(overall['B_noisy'])} | {percent(overall['WERR'])} | {percent(target)} | "
            f"{result['delta_pp']:+.3f} | {'通过' if result['pass'] else '未通过'} |"
        )
    for split in ("test-clean", "test-other"):
        passed = all(summaries[split + "_seed" + str(seed)]["pass"] for seed in (0, 1))
        lines += ["", f"{split}：{'两个seed均通过，一致' if passed else '至少一个seed未通过，不一致'}。"]
    lines += [
        "",
        "## 分组 WERR",
        "",
        "下表实际生效类型作为主面板。LS 中目标带宽≥16k的donor变为none，故另列原donor类型面板，"
        "保留这项不可消除的任务差异；URGENT 本身不做重新渲染。"
        "每个seed按自身plan筛选相同clean句子，A不使用总体clean冒充组内clean。",
    ]
    for panel in ("实际生效类型", "原donor类型"):
        lines += [
            "",
            "### " + panel,
            "",
            "| 版本 | 分组 | LS条数 | A clean WER % | B noisy WER % | 收益 WERR % | "
            "URGENT条数 | URGENT A % | URGENT B % | URGENT收益 WERR % | 差 pp |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for name, result in summaries.items():
            for group, row in sorted(result["panels"][panel].items()):
                reference = urgent[group]
                delta = "未定义" if row["delta_pp"] is None else f"{row['delta_pp']:+.3f}"
                lines.append(
                    f"| {name} | {group} | {row['count']} | {percent(row['A_clean'])} | "
                    f"{percent(row['B_noisy'])} | {percent(row['WERR'])} | {reference['count']} | "
                    f"{percent(reference['A_clean'])} | {percent(reference['B_noisy'])} | "
                    f"{percent(reference['WERR'])} | {delta} |"
                )
    lines += [
        "",
        "## 抽样后的实际比例",
        "",
        "每条LS句子按seed与稳定id等概率有放回抽取一条URGENT test meta，整组保留类型、有无RIR、"
        "SNR、带宽、clipping分位数及噪声UID/类别的关联；不独立抽取各个边际。",
        "",
        "| 数据 | none % | bandwidth % | clipping % | 有RIR % |",
        "|---|---:|---:|---:|---:|",
    ]
    counts = Counter(augmentation_parameters(row["augmentation"], int(row["fs"]))["kind"] for row in meta)
    lines.append(
        f"| URGENT原始 | {100 * counts['none'] / len(meta):.3f} | "
        f"{100 * counts['bandwidth_limitation'] / len(meta):.3f} | {100 * counts['clipping'] / len(meta):.3f} | "
        f"{100 * sum(row['rir_uid'] != 'none' for row in meta) / len(meta):.3f} |"
    )
    for directory in sorted((root / "renders").iterdir()):
        if directory.name.endswith("_probe"):
            continue
        audit = json.loads((directory / "audit.json").read_text())
        for key in ("donor_types", "effective_types"):
            counts = audit[key]
            lines.append(
                f"| {directory.name}/{key} | {100 * counts.get('none', 0) / audit['count']:.3f} | "
                f"{100 * counts.get('bandwidth_limitation', 0) / audit['count']:.3f} | "
                f"{100 * counts.get('clipping', 0) / audit['count']:.3f} | "
                f"{100 * audit['rir_count'] / audit['count']:.3f} |"
            )
    lines += [
        "",
        "## 与 URGENT 的差异",
        "",
        "LS 是干声，有RIR时直接卷积完整可商用RIR，固定长度截断与官方一致；不使用λ逆。"
        "reference取官方estimate_early_rir（onset前导加50ms），只用于诊断，不作为clean WER分母。原始LS clean才是分母。",
        "LS为16k，所有输出不高于16k。目标带宽低于16k才生效，其余归入none。"
        "素材固定复用item147 seed0的213条选中池和UID映射（155 FSD50K CC0/CC BY、58 BUT），"
        "没有从489条候选重新选池；RIR按rir_signal_configuration.json映射。",
        "冻结旋钮TUT −1.321229、DEMAND −1.590909、WHAM +1.5 dB，late_gain=1.0，没有根据本轮WER调参。",
        "",
    ]
    appendix = root / "appendix.md"
    if appendix.exists():
        lines.append(appendix.read_text())
    output.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/tmp/ls_urgent_sim/step1"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/ls_urgent_sim_step1.md"))
    parser.add_argument("--allow-pending", action="store_true", help="缺少LS结果时明确输出未完成的阶段报告")
    args = parser.parse_args()
    generate(args.root, args.output, args.allow_pending)
