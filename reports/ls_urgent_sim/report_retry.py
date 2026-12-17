"""收集新账本轮次的完整整组结果，生成允许部分完成的中文报告。"""

import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import blobfile as bf

from recipe.phimm.tools.urgent24_simulate import read_meta
from reports.ls_urgent_sim.phases import PREFIX, ROOT, SOURCES, verify_results
from reports.ls_urgent_sim.report import BASE, compare, load_details, ls_groups, official_groups

DATA = ROOT.parent
OUTPUT = Path("/tmp/ls_urgent_sim_step1.md")
TRAIN_PREFIX = "az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/train_100step"


def collect():
    completed = {}
    for source, count in SOURCES.items():
        remote = PREFIX + "/groups/" + source
        local = ROOT / "groups" / source
        if not all((local / name).exists() for name in ("complete.json", "results.jsonl")):
            if not bf.exists(remote + "/complete.json"):
                continue
            local.mkdir(parents=True, exist_ok=True)
            for name in ("complete.json", "results.jsonl"):
                bf.copy(remote + "/" + name, str(local / name), overwrite=True)
        marker = json.loads((local / "complete.json").read_text())
        path = local / "results.jsonl"
        split = "test-clean" if "test_clean" in source else "test-other"
        plans = json.loads((DATA / "renders" / (split + "_seed0") / "plan.json").read_text())
        verify_results(path, {source: {row["id"] for row in plans}})
        if marker["count"] != count or hashlib.sha256(path.read_bytes()).hexdigest() != marker["sha256"]:
            raise ValueError("完整组标记或SHA256不符: " + source)
        completed[source] = load_details(path, source)
    return completed


def transition(row):
    if row["WERR"] is None:
        return "未定义（clean错误数为0）"
    return f"WER {row['A_clean'] * 100:.4f}% → {row['B_noisy'] * 100:.4f}%（收益 {row['WERR'] * 100:.2f}%）"


def main():
    completed = collect()
    meta = read_meta(DATA / "official_meta.tsv")
    clean = [load_details(DATA / "official" / f"A{i}.jsonl", "urgent2024_clean") for i in (1, 2)]
    noisy = [load_details(DATA / "official" / f"A{i}.jsonl", "urgent2024") for i in (1, 2, 3)]
    expected = {row["id"] for row in meta}
    if any(set(run) != expected for run in clean + noisy):
        raise ValueError("官方结果不完整")
    urgent = {group: compare(clean, noisy, ids) for group, ids in official_groups(meta).items()}
    target = 1 - 9.0447 / 4.0766
    lines = [
        "# LibriSpeech URGENT 可商用模拟，第1步与100步训练数据准备",
        "",
        f"报告时间：{datetime.now(ZoneInfo('America/Los_Angeles')).isoformat()}（PST）。",
        f"base commit：`{BASE}`；分支`exp/ls-urgent-sim`，代码已推送，未开PR。",
        "",
        "收益WERR = 1 − B/A；LS的A为同一split、同组句子的原始clean，B为模拟noisy，负数表示退化。"
        "逐句n_err/n_ref分别求和后计算corpus WER，不取逐句WER平均。",
        "URGENT复用官方clean两次和noisy三次结果，先求各次corpus WER再取均值，没有重跑。"
        "主参考WER 4.0766% → 9.0447%（收益 −121.87%），A为URGENT官方clean。"
        "一致区间为−140.15%到−103.59%，每个split的两个seed均须通过。",
        "",
        "| 数据 | seed | LS（A=同split原始clean） | URGENT收益 | 差值pp | 区间判定 |",
        "|---|---:|---|---:|---:|---|",
    ]
    results = {}
    for split in ("test-clean", "test-other"):
        label = "ls_" + split.replace("-", "_")
        for seed in (0, 1):
            name = split + "_seed" + str(seed)
            if label + "_original" not in completed or label + "_seed" + str(seed) not in completed:
                lines.append(f"| {split} | {seed} | 缺完整clean或noisy组，无法计算 | −121.87% | — | 未完成 |")
                continue
            plans = json.loads((DATA / "renders" / name / "plan.json").read_text())
            panels = {}
            for panel, groups in (("实际生效类型", ls_groups(plans)), ("原donor类型", ls_groups(plans, True))):
                panels[panel] = {
                    group: compare([completed[label + "_original"]], [completed[label + "_seed" + str(seed)]], ids)
                    for group, ids in groups.items()
                }
            row = panels["实际生效类型"]["overall"]
            passed = row["WERR"] is not None and -1.4015 <= row["WERR"] <= -1.0359
            results[name] = {"panels": panels, "pass": passed}
            lines.append(
                f"| {split} | {seed} | {transition(row)} | −121.87% | "
                f"{(row['WERR'] - target) * 100:+.2f} | {'通过' if passed else '未通过'} |"
            )
    for split in ("test-clean", "test-other"):
        rows = [results.get(split + "_seed" + str(seed)) for seed in (0, 1)]
        conclusion = (
            "未完成，不能判定一致性" if not all(rows) else "一致" if all(row["pass"] for row in rows) else "不一致"
        )
        lines += ["", f"{split}：{conclusion}。"]
    lines += [
        "",
        "一致性按上表逐项判定，本轮未据此调整冻结旋钮。"
        "LS的clean基线低于URGENT，WERR分母不同会放大相对退化；"
        "分组表同时保留A/B的绝对WER，不能仅凭noisy WER接近就判断退化一致。",
        "总体差值pp对主人给定四舍五入输入计算；分组差值pp对官方逐句计数的精确值计算。",
    ]
    for panel in ("实际生效类型", "原donor类型"):
        lines += [
            "",
            "## 分组WERR：" + panel,
            "",
            "每个seed按自身plan对原始clean筛选同组句子；URGENT按官方meta筛选同组clean。",
            "",
            "| 版本 | 分组 | LS条数 | LS（A=同组LS clean） | URGENT条数 | URGENT（A=同组官方clean） | 差值pp |",
            "|---|---|---:|---|---:|---|---:|",
        ]
        for name, result in results.items():
            for group, row in sorted(result["panels"][panel].items()):
                reference = urgent[group]
                delta = "未定义" if row["WERR"] is None else f"{100 * (row['WERR'] - reference['WERR']):+.2f}"
                lines.append(
                    f"| {name} | {group} | {row['count']} | {transition(row)} | "
                    f"{reference['count']} | {transition(reference)} | {delta} |"
                )
    lines += [
        "",
        "## 完整组与GPU账本",
        "",
        f"六组共16,677条，当前完整组{len(completed)}/6，完整条数{sum(len(rows) for rows in completed.values())}；"
        "没有完整提交标记的组不报WER。",
        "解码沿用012002a7c的模型、greedy、素材、旋钮和模拟音频；"
        "5bb8c5fcc增加同一次模型加载中的120条真实预检和逐组完整持久化。"
        "六组均Ray SUCCEEDED，先完成120条结果写出核验再开始全量。"
        "精确有效配置见retry5g_20261216/effective_eval.yaml，"
        "逐句覆盖及合并SHA256见retry5g_20261216/decode_verification.json。",
        "模型为seed V2S3A："
        "`az://orngwus2cresco/data/speech/projects/xiaojul/amlt-results/"
        "fast-llm-2611v2-qwen9b-s3-flashenc-mtp-v1-1/15/qwen_hf/`；"
        "LoRA rank=0，temperature=0、do_sample=false、n=1，8×H100。",
    ]
    clock = json.loads((ROOT / "gpu_clock.json").read_text())
    lines += [
        "",
        "独立新账本上限5 GPU h，4.6 GPU h停止；旧账本不参与。0pods排队不计费。",
        "",
        "```json",
        json.dumps(clock, ensure_ascii=False, indent=2),
        "```",
    ]
    paused = ROOT / "pool_final_paused.json"
    lines += [
        "",
        "资源状态证据：`retry5g_20261216/pool_final_paused.json`。"
        if paused.exists()
        else "尚待最终Paused/0pods核验，当前不能声称资源已回收。",
    ]
    lines += [
        "",
        "## 模拟方案与抽样比例",
        "",
        "LS为干声，有RIR时直接卷积完整RIR，不走λ逆。early RIR reference仅作诊断，不用作WER分母。"
        "16k输出仅保留目标低于16k的带宽档位，其余归入none。"
        "每条句子按seed与稳定id抽取完整URGENT meta donor，"
        "保留类型、有无RIR、SNR、带宽、clipping分位数及噪声类别的联合关联。",
        "",
        "固定213条噪声：76 CC0、79 CC BY 3.0、58 BUT CC BY 4.0；"
        "RIR为BUT与pyroomacoustics合成，沿用rir_signal_configuration.json。"
        "r2冻结旋钮TUT −1.321229、DEMAND −1.590909、WHAM +1.5 dB，late_gain=1.0，没有按LS WER调参。",
        "",
        "| 数据 | donor none/bandwidth/clipping % | 实际 none/bandwidth/clipping % | RIR % |",
        "|---|---|---|---:|",
        "| URGENT | 31.4/33.9/34.7 | 31.4/33.9/34.7 | 17.4 |",
    ]
    for path in sorted((DATA / "renders").glob("*/audit.json")):
        audit = json.loads(path.read_text())
        distributions = [
            "/".join(
                f"{100 * audit[key].get(kind, 0) / audit['count']:.3f}"
                for kind in ("none", "bandwidth_limitation", "clipping")
            )
            for key in ("donor_types", "effective_types")
        ]
        lines.append(
            f"| {path.parent.name} | {distributions[0]} | {distributions[1]} | "
            f"{100 * audit['rir_count'] / audit['count']:.3f} |"
        )
    lines += ["", (DATA / "signals.md").read_text(), "", "## 12,800条训练音频准备（未提交训练）", ""]
    train = {}
    if bf.exists(TRAIN_PREFIX + "/summary.json"):
        with bf.BlobFile(TRAIN_PREFIX + "/summary.json", "r") as stream:
            train = json.load(stream)
        if train.get("zip_index_verified_count") != 12800:
            raise ValueError("训练卷尚未完成ZIP64 range逐条核验，不能交付")
        lines += [
            "固定抽样seed=20261217，模拟seed=0；全体281,241条按split条数比例最大余数分层抽12,800条，"
            "一版16k noisy，不保存reference。"
            "nice19、ionice3、单进程、BLAS线程1，在独立CPU节点执行，未提交训练。",
            "已有TSV和原始Blob目录均只有280,393条，缺848条，故不能直接充当完整母体。"
            "实际从固定revision的openslr/librispeech_asr镜像只读id/text列建立281,241条完整清单，"
            "按条数比例抽样；仅对入选且Blob缺失的句子补取原始FLAC，逐句核对id/text和16k mono。"
            "镜像revision、补齐ID及原音频SHA256在selection.json存档，完整母体清单也已归档。",
            "",
            "```json",
            json.dumps(train, ensure_ascii=False, indent=2),
            "```",
            "",
            "清单、逐条许可、音频hash和整卷均已归档；summary记录Blob回读条数及SHA256。"
            f"另已核验{train['zip_index_verified_count']}个ZIP range的实际payload SHA256及帧数，"
            f"其中{train['zip64_large_offset_count']}个offset跨过4GiB边界；"
            "offset按local header读取，避免中央目录Zip64 extra与local extra不同造成索引偏移。"
            "100步×batch128正好消费12,800个样本位置，相当于本子集1 epoch；"
            "原v2d_eurs的2,734步若复用本子集，需27.34个样本曝光epoch，需另行调整训练epoch配置，此处未执行。",
        ]
        factor = 281241 / train["count"]
        lines += [
            "",
            f"实测音频总时长{train['audio_hours']:.4f}小时；渲染CPU累计{train['render_cpu_s']:.3f}秒，"
            f"每条{train['cpu_s_per_utterance']:.6f} CPU秒；"
            f"墙钟{train['render_wall_s']:.3f}秒，每条{train['wall_s_per_utterance']:.6f}秒。"
            "CPU时间用time.process_time积分，墙钟另含输入读取等待；均不含母体metadata读取和最终归档。",
            "",
            "| 规模 | 条数 | 音频小时 | 单进程渲染CPU小时 | 单进程墙钟小时 | ZIP_STORED GiB |",
            "|---|---:|---:|---:|---:|---:|",
            f"| 100步用量，实测 | 12800 | {train['audio_hours']:.4f} | "
            f"{train['render_cpu_s'] / 3600:.4f} | {train['render_wall_s'] / 3600:.4f} | "
            f"{train['audio_zip_bytes'] / 2**30:.4f} |",
            f"| 全量LS，按本次每条实测外推 | 281241 | {train['audio_hours'] * factor:.2f} | "
            f"{train['render_cpu_s'] / 3600 * factor:.3f} | {train['render_wall_s'] / 3600 * factor:.3f} | "
            f"{train['audio_zip_bytes'] / 2**30 * factor:.3f} |",
            "",
            "全量为按分层随机样本均值的估算，未执行；远程Blob吞吐及句长差异会影响墙钟。"
            "下节保留先前按标称960小时和test渲染外推的旧估算供对照，CPU预算以本次实测更直接。",
        ]
    else:
        lines += ["尚未完成训练音频归档与回读核验，不能报告为已完成。"]
    lines += [
        "",
        (DATA / "estimates.md")
        .read_text()
        .replace("第2步估算（未执行）", "全量训练规模估算（全量未执行）")
        .replace(
            "本轮未渲染任何训练音频，也未提交训练。",
            "全量训练音频未生成；新增12,800条准备状态见上节，未提交训练。",
        ),
        "",
        "归档：`az://orngwus2cresco/data/boren/data/verl/ls_urgent_sim/step1/`；训练样本归档：`"
        + TRAIN_PREFIX
        + "/`。",
        "",
        "本轮未提交任何训练，仅暂停本任务专用GPU pool；未更改其他pool配置或停止他人任务。",
    ]
    OUTPUT.write_text("\n".join(lines) + "\n")
    OUTPUT.with_suffix(".json").write_text(
        json.dumps(
            {
                "completed_sources": list(completed),
                "LS": results,
                "URGENT": urgent,
                "gpu_clock": clock,
                "train100": train,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
