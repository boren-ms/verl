"""仅估算第2步：LS noisy数据规模、CPU、存储和固定步数对应epoch。"""

import json
import math
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path("/tmp/ls_urgent_sim/step1")
COUNTS = {"train-clean-100": 28539, "train-clean-360": 104014, "train-other-500": 148688}
HOURS = {"train-clean-100": 100, "train-clean-360": 360, "train-other-500": 500}


def flatten(value):
    if isinstance(value, list):
        return [row for child in value for row in flatten(child)]
    return [value]


def main():
    config = OmegaConf.to_container(OmegaConf.load(ROOT / "effective_v2d_eurs.yaml"), resolve=True)
    steps = config["trainer"]["total_training_steps"]
    batch = config["data"]["train_batch_size"]
    assert (steps, batch, config["trainer"]["total_epochs"]) == (2734, 128, 2)
    audits = [
        json.loads(path.read_text())
        for path in sorted((ROOT / "renders").glob("*/audit.json"))
        if "_probe" not in str(path)
    ]
    assert len(audits) == 8
    seconds_per_audio_second = sum(row["wall_s"] for row in audits) / sum(row["samples"] / 16000 for row in audits)
    total = sum(COUNTS.values())
    total_hours = sum(HOURS.values())
    old_budget = next(row["sample"] for row in config["data"]["mix"][0]["datasource"] if row["name"] == "noisy_ls")
    plans = [(name, count, HOURS[name]) for name, count in COUNTS.items()]
    plans += [
        ("全量LS，一版noisy", total, total_hours),
        ("旧noisy_ls规模对照，一版noisy", old_budget, total_hours * old_budget / total),
    ]
    estimates = []
    lines = [
        "## 第2步估算（未执行）",
        "",
        "按主人最新决定，第2步只用模拟LS noisy，不保留原v2d_eurs其他数据，也不混LS clean。"
        "全量三份训练集共281,241条；一份固定模拟只需每条生成一次，epoch复用已有音频。"
        "本轮未渲染任何训练音频，也未提交训练。",
        "",
        f"Hydra实际组合确认：total_training_steps={steps}、train_batch_size={batch}、total_epochs=2，"
        f"共消费{steps * batch:,}个样本位置。全量LS约{steps * batch / total:.4f}个样本曝光epoch；"
        f"drop_last后每epoch为{total // batch:,}步，2个epoch足以达到目标，"
        f"实际约{steps / (total // batch):.4f}个dataloader epoch。",
        "",
        f"原配方每epoch混合175,056条，其中noisy_ls预算{old_budget:,}条，两epoch共40,848个noisy_ls位置。"
        "这个旧预算仅用于规模对照，不是新方案的数据混合设置。"
        f"若新训练也只保留20,424条，则需{steps * batch / old_budget:.4f}个样本曝光epoch，"
        f"每epoch仅{old_budget // batch}步，2 epochs最多318步，达不到2,734步；至少需"
        f"{math.ceil(steps / (old_budget // batch))}个dataloader epochs。这是估算，不自动更改训练配方。",
        "",
        "时长按OpenSLR分区名称的100/360/500小时标称值估算，未扫描全量训练音频；"
        "旧20,424条对照假设时长分布与全量相同。CPU用本轮八份正式渲染的累计进程墙钟/音频秒数外推，"
        "包含每份启动、素材读取、解码和写WAV的开销；这是单线程进程等效CPU时间，不是精确CPU占用积分。"
        "训练集FLAC解码、远程存储和更长句子会带来偏差，给出0.7–2倍范围，不包含原始素材下载或Blob上传。",
        "",
        f"本轮测得每音频秒约{seconds_per_audio_second:.6f}秒单线程进程墙钟；最多2个worker。",
        "",
        "| 规模 | 条数 | 标称/估算音频h | 单线程等效CPU h | 2 worker墙钟h | 墙钟范围h | PCM16 WAV GiB |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, count, hours in plans:
        cpu_hours = hours * seconds_per_audio_second
        storage = hours * 3600 * 16000 * 2 + 44 * count
        result = {
            "name": label,
            "count": count,
            "audio_hours_estimated": hours,
            "cpu_equivalent_hours": cpu_hours,
            "two_worker_wall_hours": cpu_hours / 2,
            "wav_bytes": storage,
            "exposure_epochs": steps * batch / count,
        }
        estimates.append(result)
        lines.append(
            f"| {label} | {count:,} | {hours:.2f} | {cpu_hours:.3f} | {cpu_hours / 2:.3f} | "
            f"{cpu_hours / 2 * 0.7:.3f}–{cpu_hours / 2 * 2:.3f} | {storage / 2**30:.3f} |"
        )
    lines += [
        "",
        "ZIP_STORED和tar不会压缩PCM。一版全量输出约103 GiB；若本地同时保留散WAV与ZIP，"
        "仅noisy部分峰值约206 GiB；另加原始FLAC及索引，建议预留约300 GiB。"
        "两版模拟的最终noisy存储和渲染成本约翻倍；本估算主方案是一版全量。"
        "reference只保留少量诊断句，不生成整份reference。",
        "",
        "### 原v2d_eurs实际训练清单（仅查阅）",
        "",
        "下表由本轮base commit的Hydra组合配置提取，完整配置另存effective_v2d_eurs.yaml。",
        "",
        "| data_source | jsonl_paths |",
        "|---|---|",
    ]
    for row in flatten(config["data"]["train_data"]):
        source = row["post_process"]["add_field"]["fields"]["data_source"]
        lines.append(f"| {source} | `{row['jsonl_paths']}` |")
    lines += ["", "### 原v2d_eurs实际验证清单（仅查阅）", "", "| data_source | jsonl_paths |", "|---|---|"]
    for row in flatten(config["data"]["val_data"]):
        source = row["post_process"]["add_field"]["fields"]["data_source"]
        lines.append(f"| {source} | `{row['jsonl_paths']}` |")
    lines += [
        "",
        "验证集配置来自openlong_seg_verb_langhint_zip、zh_aishell_urgent2024_verb_langhint_zip和"
        "es_mls_verb_langhint_zip。新训练的验证数据将使用本轮生成的模拟dev-clean/dev-other；"
        "具体训练配置留待第2步，不执行原验证集解码。",
        "",
    ]
    (ROOT / "estimates.json").write_text(
        json.dumps(
            {"seconds_per_audio_second": seconds_per_audio_second, "training_estimates": estimates},
            ensure_ascii=False,
            indent=2,
        )
    )
    (ROOT / "estimates.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
