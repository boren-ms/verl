"""汇总只读停顿诊断，生成中文主表、逐语言表与人工抽查材料。"""

import argparse
import collections
import csv
import gzip
import json
import os
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from core import FA_DEFINITION, rates
from identity import canonical_digest, file_digest
from pause_core import PAUSE_DEFINITION
from pause_diagnosis import pst_now, reference_words, selected_groups
from run import dump, jsonl, load

TERMS = ("reference", "miss", "FA", "conf")
LABELS = ("silence", "voiced", "intermediate")
BIN_ORDER = ("all", "<0.2", "0.2-0.5", "0.5-1", "1-2", ">2")


def load_records(root):
    manifest = load(root / "frozen/input-manifest.json")
    runtime_paths = sorted((root / "diagnosis").glob("runtime-*.json"))
    runtimes = [load(path) for path in runtime_paths]
    if not runtimes or len({item["fingerprint"] for item in runtimes}) != 1:
        raise ValueError("Missing or mixed acoustic runtime identities")
    runtime = runtimes[0]
    if runtime["fingerprint"] != canonical_digest(
        {key: value for key, value in runtime.items() if key != "fingerprint"}
    ):
        raise ValueError("Runtime identity is corrupt")
    expected = {}
    for path in (root / "frozen/output").glob("*/M0/r1/*/A/summary.json"):
        baseline = load(path)
        uvad_path = path.parent.parent / "U-VAD/summary.json"
        for record in baseline["records"]:
            key = (baseline["dataset"], baseline["language"], record["id"])
            if key in expected:
                raise ValueError("Duplicate original session")
            expected[key] = (baseline["input_fingerprint"], record, file_digest(path), file_digest(uvad_path))
    if len(expected) != 1458:
        raise ValueError("Requires exactly 1413 DAIS-2 and 45 DavidAI original M0 r1 sessions")
    records = {}
    for path in sorted((root / "diagnosis").glob("*/*/*.json")):
        record = load(path)
        key = (record["dataset"], record["language"], record["id"])
        if key not in expected or key in records:
            raise ValueError("Unexpected or duplicate acoustic session")
        input_fingerprint, baseline, baseline_sha, uvad_sha = expected[key]
        group_key = "/".join((key[0], "M0", "r1", key[1]))
        if input_fingerprint != manifest["expected_input_fingerprints"][group_key]:
            raise ValueError("Original stage-0 input manifest mismatch")
        word_path = root / "dais/prepared/references" / key[1] / "speaker_words.jsonl"
        word_sha = file_digest(word_path) if key[0] == "DAIS-2" else None
        expected_signature = canonical_digest(
            [runtime["fingerprint"], input_fingerprint, key[2], baseline_sha, uvad_sha, word_sha]
        )
        if record.get("signature") != expected_signature or record.get("runtime_fingerprint") != runtime["fingerprint"]:
            raise ValueError("Acoustic result identity mismatch")
        if (
            record.get("input_fingerprint") != input_fingerprint
            or record.get("baseline_summary_sha256") != baseline_sha
            or record.get("U_VAD_summary_sha256") != uvad_sha
            or record.get("reference_words_sha256") != word_sha
        ):
            raise ValueError("Acoustic source metadata differs from verified inputs")
        if record.get("definition") != PAUSE_DEFINITION or record.get("FA_definition") != FA_DEFINITION:
            raise ValueError("Unverified acoustic or FA definition")
        if not record.get("baseline_reproduced") or not record.get("U_VAD_counts_reproduced"):
            raise ValueError("Incomplete A or U-VAD reproduction")
        if any(abs(record["A"][term] - baseline[term]) > 1e-8 for term in TERMS):
            raise ValueError("Baseline numbers differ from original r1")
        if abs(record["A"]["reference"] - record["B"]["reference"]) > 0.00005:
            raise ValueError("Reference denominator changed")
        if abs(record["A"]["miss"] - record["B"]["miss"]) > 0.002:
            raise ValueError("Silence-only oracle changes miss")
        records[key] = record
    if set(records) != set(expected):
        raise ValueError(f"Incomplete session coverage: {len(records)}/{len(expected)}")
    return records, runtime


def interval_totals(record, category="interior"):
    totals = collections.Counter()
    for interval in record["intervals"]:
        if interval["category"] == category:
            totals[interval["label"]] += interval["duration_s"]
    return totals


def bootstrap(records, seed=20261218):
    if not records:
        raise ValueError("Empty paired sample")
    baseline = np.array([[record["A"][term] for term in TERMS] for record in records])
    oracle = np.array([[record["B"][term] for term in TERMS] for record in records])
    interior = np.array([[interval_totals(record)[label] for label in LABELS] for record in records])
    arrays = np.concatenate((baseline, oracle, interior), axis=1)
    rng = np.random.default_rng(seed)
    samples = []
    for offset in range(0, 10000, 128):
        indices = rng.integers(0, len(records), size=(min(128, 10000 - offset), len(records)))
        totals = arrays[indices].sum(axis=1)
        baseline_der = 100 * totals[:, 1:4].sum(axis=1) / totals[:, 0]
        oracle_der = 100 * totals[:, 5:8].sum(axis=1) / totals[:, 4]
        baseline_miss = 100 * totals[:, 1] / totals[:, 0]
        oracle_miss = 100 * totals[:, 5] / totals[:, 4]
        share = np.divide(
            100 * totals[:, 8],
            totals[:, 8:11].sum(axis=1),
            out=np.zeros(len(totals)),
            where=totals[:, 8:11].sum(axis=1) > 0,
        )
        samples.append(
            np.stack(
                (
                    baseline_der,
                    oracle_der,
                    100 * (1 - oracle_der / baseline_der),
                    baseline_miss,
                    oracle_miss,
                    oracle_miss - baseline_miss,
                    share,
                ),
                axis=1,
            )
        )
    samples = np.concatenate(samples)
    baseline_rates = rates(dict(zip(TERMS, baseline.sum(axis=0), strict=True)))
    oracle_rates = rates(dict(zip(TERMS, oracle.sum(axis=0), strict=True)))
    totals = interior.sum(axis=0)
    names = ("A_DER", "B_DER", "gain", "A_miss", "B_miss", "miss_delta_pp", "interior_silence_share")
    return dict(
        sessions=len(records),
        A=baseline_rates,
        B=oracle_rates,
        A_counts=dict(zip(TERMS, baseline.sum(axis=0).tolist(), strict=True)),
        B_counts=dict(zip(TERMS, oracle.sum(axis=0).tolist(), strict=True)),
        gain=100 * (1 - oracle_rates["DER"] / baseline_rates["DER"]),
        miss_delta_pp=oracle_rates["miss"] - baseline_rates["miss"],
        interior_silence_share=100 * totals[0] / totals.sum() if totals.sum() else None,
        CI={name: np.percentile(samples[:, index], [2.5, 97.5]).tolist() for index, name in enumerate(names)},
    )


def distribution_rows(records, dataset, language):
    denominator = sum(record["A"]["reference"] for record in records)
    all_fa = sum(record["A"]["FA"] for record in records)
    rows = []
    for category in ("interior", "edge"):
        intervals = [
            interval for record in records for interval in record["intervals"] if interval["category"] == category
        ]
        for duration_bin in BIN_ORDER:
            selected = [
                interval for interval in intervals if duration_bin == "all" or interval["duration_bin"] == duration_bin
            ]
            category_seconds = sum(interval["duration_s"] for interval in selected)
            for label in LABELS:
                selected_label = [interval for interval in selected if interval["label"] == label]
                seconds = sum(interval["duration_s"] for interval in selected_label)
                rows.append(
                    dict(
                        dataset=dataset,
                        language=language,
                        category=category,
                        duration_bin=duration_bin,
                        label=label,
                        intervals=len(selected_label),
                        seconds=seconds,
                        reference_s=denominator,
                        category_FA_s=category_seconds,
                        pp=100 * seconds / denominator,
                        category_share=100 * seconds / category_seconds if category_seconds else None,
                        all_FA_share=100 * seconds / all_fa if all_fa else None,
                    )
                )
    other = sum(record["other_FA_s"] for record in records)
    rows.append(
        dict(
            dataset=dataset,
            language=language,
            category="other",
            duration_bin="all",
            label="not_acoustically_classified",
            intervals=None,
            seconds=other,
            reference_s=denominator,
            category_FA_s=other,
            pp=100 * other / denominator,
            category_share=100 if other else None,
            all_FA_share=100 * other / all_fa,
        )
    )
    return rows


def voiced_rows(records, dataset, language):
    denominator = sum(record["A"]["reference"] for record in records)
    result = []
    for category in ("interior", "edge"):
        for subtype in ("near_word_boundary", "other", "unavailable"):
            intervals = [
                interval
                for record in records
                for interval in record["intervals"]
                if interval["category"] == category
                and interval["label"] == "voiced"
                and interval["voiced_subtype"] == subtype
            ]
            seconds = sum(interval["duration_s"] for interval in intervals)
            result.append(
                dict(
                    dataset=dataset,
                    language=language,
                    category=category,
                    subtype=subtype,
                    intervals=len(intervals),
                    seconds=seconds,
                    pp=100 * seconds / denominator,
                )
            )
    return result


def uvad_summary(records):
    total = collections.Counter()
    for record in records:
        total.update(record["U_VAD_missed"])
    result = dict(total)
    for category in ("remaining", "uncut"):
        denominator = total[f"{category}_s"]
        result[f"{category}_silence_share"] = (
            100 * total[f"silence_{category}_s"] / denominator if denominator else None
        )
    return result


def decision(comparisons):
    if set(comparisons) != {"DAIS-2", "DavidAI"}:
        raise ValueError("Both complete datasets are required")
    values = list(comparisons.values())
    if all(
        value["interior_silence_share"] >= 60 and value["gain"] >= 25 and value["CI"]["gain"][0] > 0 for value in values
    ):
        return "模型侧值得做"
    if all(value["interior_silence_share"] < 30 for value in values) or all(value["gain"] < 10 for value in values):
        return "收尾"
    return "待定"


def choose_cases(records, count):
    candidates = sorted(
        [
            (key, interval)
            for key, record in records.items()
            for interval in record["intervals"]
            if interval["category"] == "interior" and interval["label"] == "voiced"
        ],
        key=lambda item: (*item[0], item[1]["start"], item[1]["speaker"]),
    )
    if len(candidates) < count:
        raise ValueError("Insufficient voiced intervals for the requested manual sample")
    return [candidates[index] for index in np.linspace(0, len(candidates) - 1, count, dtype=int)]


def sample_context(root, selected):
    targets = {key for key, interval in selected}
    contexts = {}
    for group in selected_groups(root):
        word_map = {}
        if group["dataset"] == "DAIS-2" and any(
            key[0] == group["dataset"] and key[1] == group["language"] for key in targets
        ):
            word_map = {
                row["id"]: [
                    dict(start=float(word["start_time"]), end=float(word["end_time"]), text=word["words"])
                    for word in row["words"]
                ]
                for row in jsonl(root / "dais/prepared/references" / group["language"] / "speaker_words.jsonl")
            }
        for session in group["sessions"]:
            key = (group["dataset"], group["language"], session["id"])
            if key in targets:
                contexts[key] = (session, word_map.get(session["id"], reference_words(session["metadata"])))
    cases = []
    for key, interval in selected:
        session, words = contexts[key]
        before = sorted(
            [word for word in words if word["end"] <= interval["start"] + 0.002], key=lambda word: word["end"]
        )
        after = sorted(
            [word for word in words if word["start"] >= interval["end"] - 0.002], key=lambda word: word["start"]
        )
        hypothesis = [
            segment
            for segment in session["hypothesis"]
            if segment["speaker"] == interval["speaker"]
            and max(segment["start"], interval["start"]) < min(segment["end"], interval["end"])
        ]
        cases.append(
            dict(
                dataset=key[0],
                language=key[1],
                session=key[2],
                **interval,
                reference_before=before[-3:] if before else [],
                reference_after=after[:3] if after else [],
                word_context_available=bool(words),
                MOSS_segments=hypothesis,
            )
        )
    return cases


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def format_ci(value, limits):
    return f"{value:.3f} [{limits[0]:.3f}, {limits[1]:.3f}]"


def markdown_report(comparisons, languages, distributions, uvad, verdict, runtime, resources):
    lines = [
        "# 停顿诊断：参考里的停顿是否真是声学静音",
        "",
        f"生成时间：{pst_now()}。**预注册判定：{verdict}。**",
        "",
        "只用既有 M0 r1（不是第 0 阶段 r1+r2 的聚合 A）；DAIS-2 21 语言共 1413 会话，DavidAI 45 会话。"
        "未训练、未重新运行 ASR、未运行强制对齐；波形读取仅计算声学诊断。",
        "",
        f"代码 commit：`{runtime['code_head']}`；PR #41 保持 Draft，不合并，"
        "等待独立 reviewer 与真人逐行审核及亲自测试。",
        "",
        "错误率收益统一为 `1 − B/A`，A=M0 r1，B=只在完整、判为静音的参考停顿处切段的 oracle；"
        "所有错误率、收益和静音占比单位均为 %。方括号为会话级 paired bootstrap 10000 次的 percentile 95% CI，"
        "seed=20261218；FA pp 和 miss 增量单位为百分点。",
        "",
        "## 两集主表与 CI",
        "",
        "| 集合 | 段内 FA 静音占比 [95% CI] | A DER [95% CI] | B DER [95% CI] |"
        " 收益 1 − B/A [95% CI] | A miss | B miss | miss 增量 pp [95% CI] |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for dataset, value in comparisons.items():
        limits = value["CI"]
        lines.append(
            f"| {dataset} | {format_ci(value['interior_silence_share'], limits['interior_silence_share'])} |"
            f" {format_ci(value['A']['DER'], limits['A_DER'])} | {format_ci(value['B']['DER'], limits['B_DER'])} |"
            f" {format_ci(value['gain'], limits['gain'])} | {value['A']['miss']:.3f} | {value['B']['miss']:.3f} |"
            f" {format_ci(value['miss_delta_pp'], limits['miss_delta_pp'])} |"
        )
    lines += [
        "",
        "静音版 oracle 只删参考无语音处，所以 miss 不增加；此处不声称能够替代 ASR 或自动证明模型训练可获得该上限。"
        "A/B 的原始 reference/miss/FA/conf speaker-seconds 与 miss 的单独 95% CI 见 `results.json`。",
        "",
        "## FA 的声学构成（按时长加权，单位 pp）",
        "",
        "pp 的分母是该集合 M0 r1 的总参考 speaker-seconds，不是区间数量；三类加其他必须加总到 A 的 FA。",
        "",
        "| 集合 | hypothesis 位置 | 静音 pp | 有声 pp | 介于之间 pp | 位置 FA 合计 pp |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for dataset in comparisons:
        for category in ("interior", "edge"):
            rows = {
                row["label"]: row
                for row in distributions
                if row["dataset"] == dataset
                and row["language"] == "all"
                and row["category"] == category
                and row["duration_bin"] == "all"
            }
            lines.append(
                f"| {dataset} | {'段内停顿' if category == 'interior' else '贴段首尾'} | {rows['silence']['pp']:.3f} |"
                f" {rows['voiced']['pp']:.3f} | {rows['intermediate']['pp']:.3f} |"
                f" {sum(row['pp'] for row in rows.values()):.3f} |"
            )
        other = next(
            row
            for row in distributions
            if row["dataset"] == dataset and row["language"] == "all" and row["category"] == "other"
        )
        lines.append(f"| {dataset} | 其他（参考有声时多报 speaker） | — | — | — | {other['pp']:.3f} |")
    lines += [
        "",
        "`distribution.csv` 给出全部时长档（含 `<0.2 s` 补充档）、每档 speaker-seconds/pp/占该位置 FA 的 %，"
        "并包含 DAIS-2 逐语言。`voiced-boundaries.csv` 按区间中点到参考词边界 ≤0.1 s / 其他拆分有声 FA；"
        "区间到边界的最短距离也保存在逐区间产物里，不把长停顿只因端点贴边就全部算作贴边。",
        "",
        "## U-VAD 漏切对照",
        "",
        "候选为一个 hypothesis 段完整跨越的参考全局停顿 ≥0.2 s，按 speaker 并集计 speaker-seconds。"
        "漏切时长是原 U-VAD 仍保留的部分；另外列出停顿内完全没有正长度删除的候选。",
        "",
        "| 集合 | 候选 speaker·s | 漏切 speaker·s | 漏切中静音 % | 完全未切 speaker·s | 完全未切中静音 % |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for dataset, value in uvad.items():
        lines.append(
            f"| {dataset} | {value.get('candidate_s', 0):.3f} | {value.get('remaining_s', 0):.3f} |"
            f" {value['remaining_silence_share']:.3f} | {value.get('uncut_s', 0):.3f} |"
            f" {value['uncut_silence_share']:.3f} |"
        )
    lines += [
        "",
        "漏切中静音占比低，支持‘多数漏切并非本协议下的静音’，不能简单归咎于 VAD 参数；"
        "占比高则提示参数/切点或声学方法仍有改进空间。完整分子和分母见 `results.json`，不拿区间数替代时长。",
        "",
        "## DAIS-2 逐语言 oracle 与 CI",
        "",
        "| 语言 | 会话数 | 段内静音 % | A DER | B DER | 收益 1 − B/A [95% CI] | A miss | B miss |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for language, value in languages.items():
        lines.append(
            f"| {language} | {value['sessions']} | {value['interior_silence_share']:.3f} | {value['A']['DER']:.3f} |"
            f" {value['B']['DER']:.3f} | {format_ci(value['gain'], value['CI']['gain'])} |"
            f" {value['A']['miss']:.3f} | {value['B']['miss']:.3f} |"
        )
    lines += [
        "",
        "## 方法、人工抽查与边界",
        "",
        "完整预注册见 `PREREGISTRATION.md`，阈值不根据结果回调：32 ms 帧；噪声底为会话能量 p10；"
        "静音要求 VAD P(speech)<0.5 占至少80%，且能量≤噪声底+3 dB 占至少80%；"
        "有声要求 VAD P(speech)≥0.5 占至少80%，其他为介于之间。"
        "相对参考语音中位能量和噪声底的逐区间 dB 差全部保留。",
        "",
        f"VAD 模式：`{runtime['vad']['mode']}`；官方 `silero-vad==6.2.0` 自带 JIT、MIT 许可，"
        "权重 SHA-256、依赖版本与全部源码 SHA 见 `runtime.json`。"
        "神经 VAD 不等于人工声学真值；噪声、气声、远场语音和帧边缘污染可能进入介于之间。"
        "因此‘非静音’不等于已证明是参考错误，尤其不可把所有介于之间都称为有声。",
        "",
        "`manual-cases.json` / `manual-cases.md` 提供20个有真实参考词时间的 DAIS-2 有声段内区间，"
        "包含会话/语言/起止/参考前后各3词/相交 MOSS 文本，固定排序后等距抽样；另给10个 DavidAI 补充例。"
        "DavidAI 的第0阶段 `reference_words` 只有 speaker/text，没有任何词时间；"
        "不能凭粗段或均匀插值伪造前后词和 ≤0.1 s 词边界分类，因此 DavidAI 此项明确标不可用，"
        "补充例仍给原始 MOSS 以便按时间听查。",
        "",
        "FA 分类保持 `hypothesis-boundaries-v1`，与 `FA-CORRECTION.md` 一致；other 只给总量。"
        "逐会话 A 的 reference/miss/FA/conf 复现及 U-VAD reference/miss/FA 复现全部通过，"
        "输入组指纹与第0阶段 manifest 完全一致；只改变 activity，原 transcript SHA 不变。"
        "DAIS-2 用原官方 toolkit，DavidAI 用同 SHA 的 md-eval-22，collar=0。",
        "",
        "判定门槛保持：两集静音占段内 FA 均≥60%，且两集 DER 收益均≥25%且 CI 不含0，才判模型侧值得做；"
        "两集静音占比均<30%，或两集收益均<10%，判收尾；其余待定。这个判断不排除以后对其他问题开展模型工作。",
        "",
        "## 资源与交付身份",
        "",
        "计算放置：`prod-westus2-cw-6 / boren / remax-sc23-nosc23-n1-critical-0`，"
        "启动前128 CPU、load1约16（低于64）；nice19、各数值库单线程、并发1，`CUDA_VISIBLE_DEVICES=`，"
        "无 GPU 调用，无新建或 resume pool，未改训练 checkout。",
        "",
        f"本次生产诊断与报告进程实际测得 CPU 合计：{resources['production_and_report_cpu_s']:.3f} s = "
        f"{resources['production_and_report_cpu_s'] / 3600:.6f} CPU·h；这不是 GPU 计费时长。"
        "基准、失败尝试与测试的独立资源日志在 `resources/`，不伪称生产进程 CPU 包含工具安装、上传或 IO 等待。"
        "远程 `/tmp/pause-diagnosis-20261218` 在产物取回并核验后清理。",
        "",
        "逐会话与逐区间证据见 `sessions.jsonl.gz` / `intervals.jsonl.gz`；"
        "原始逐帧 dB 和神经概率见 `frames.tar.gz`，每32 ms一帧，末帧按有效长度。"
        "`provenance.json` 记录原输入组指纹、来源 summary SHA、代码/模型身份、产物 SHA 与覆盖审计。"
        "结果仓只发布获准的必要短案例文本，不提交音频、完整参考、完整 hypothesis、token 或 SAS。",
        "",
    ]
    return "\n".join(lines)


def write_cases(path, cases):
    lines = [
        "# 有声 FA 区间人工抽查",
        "",
        "按固定排序等距抽样；DAIS-2 主样本20个，DavidAI补充10个（参考词时间不可用）。"
        "完整相交 MOSS 段文本保留在 `manual-cases.json`；下表仅显示前240字符。",
        "",
        "| 集合/语言 | 会话 | 起止 s | 参考前3词 | 参考后3词 | MOSS 文本摘录 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for case in cases:
        before = " ".join(word["text"] for word in case["reference_before"]) or "不可用"
        after = " ".join(word["text"] for word in case["reference_after"]) or "不可用"
        text = " / ".join(segment["text"] for segment in case["MOSS_segments"])
        values = [before, after, text[:240]]
        values = [value.replace("|", "\\|").replace("\n", " ") for value in values]
        lines.append(
            f"| {case['dataset']}/{case['language']} | `{case['session']}` | {case['start']:.3f}–{case['end']:.3f} |"
            f" {values[0]} | {values[1]} | {values[2]} |"
        )
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if os.getpriority(os.PRIO_PROCESS, 0) != 19 or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Requires nice19 and no visible GPU")
    root = args.root.resolve()
    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(root / "runtime/src"), str(root / "runtime/plugins/vibevoice_asr/src")]
    started = time.monotonic()
    records, runtime = load_records(root)
    comparisons = {}
    languages = {}
    distributions = []
    boundaries = []
    uvad = {}
    for dataset in ("DAIS-2", "DavidAI"):
        selected = [record for key, record in records.items() if key[0] == dataset]
        comparisons[dataset] = bootstrap(selected)
        uvad[dataset] = uvad_summary(selected)
        distributions.extend(distribution_rows(selected, dataset, "all"))
        boundaries.extend(voiced_rows(selected, dataset, "all"))
        if dataset == "DAIS-2":
            for language in sorted({record["language"] for record in selected}):
                by_language = [record for record in selected if record["language"] == language]
                languages[language] = bootstrap(by_language)
                distributions.extend(distribution_rows(by_language, dataset, language))
                boundaries.extend(voiced_rows(by_language, dataset, language))
    verdict = decision(comparisons)
    if len(languages) != 21:
        raise ValueError("DAIS-2 requires all 21 languages")
    result = dict(
        time_pst=pst_now(), decision=verdict, comparisons=comparisons, DAIS2_languages=languages, U_VAD_missed=uvad
    )
    dump(destination / "results.json", result)
    dump(destination / "runtime.json", runtime)
    write_csv(destination / "distribution.csv", distributions)
    write_csv(destination / "voiced-boundaries.csv", boundaries)
    with (
        gzip.open(destination / "intervals.jsonl.gz", "wt") as intervals_handle,
        gzip.open(destination / "sessions.jsonl.gz", "wt") as sessions_handle,
    ):
        for key, record in records.items():
            sessions_handle.write(
                json.dumps(
                    {name: value for name, value in record.items() if name not in ("intervals", "oracle_activity")},
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
            for interval in record["intervals"]:
                intervals_handle.write(
                    json.dumps(
                        dict(dataset=key[0], language=key[1], session=key[2], **interval),
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )
    samples = choose_cases({key: record for key, record in records.items() if key[0] == "DAIS-2"}, 20)
    samples += choose_cases({key: record for key, record in records.items() if key[0] == "DavidAI"}, 10)
    cases = sample_context(root, samples)
    dump(destination / "manual-cases.json", cases)
    write_cases(destination / "manual-cases.md", cases)
    shutil.copyfile(Path(__file__).with_name("PAUSE_PROTOCOL.md"), destination / "PREREGISTRATION.md")
    source_directory = destination / "source-snapshot"
    source_directory.mkdir(exist_ok=True)
    for path in Path(__file__).parent.glob("*.py"):
        shutil.copyfile(path, source_directory / path.name)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    production_resources = [load(path) for path in sorted((root / "diagnosis").glob("resources-*.json"))]
    if not production_resources or sum(item["processed"] for item in production_resources) != 1458:
        raise ValueError("Production resource journals are incomplete")
    resource_summary = dict(
        time_pst=pst_now(),
        report_cpu_s=usage.ru_utime + usage.ru_stime,
        report_wall_s=time.monotonic() - started,
        production=production_resources,
    )
    resource_summary["production_and_report_cpu_s"] = (
        sum(item["cpu_s"] + item["child_cpu_s"] for item in production_resources) + resource_summary["report_cpu_s"]
    )
    dump(destination / "resource-summary.json", resource_summary)
    (destination / "README.md").write_text(
        markdown_report(comparisons, languages, distributions, uvad, verdict, runtime, resource_summary)
    )
    provenance = dict(
        time_pst=pst_now(),
        code_head=runtime["code_head"],
        runtime_fingerprint=runtime["fingerprint"],
        report_source_sha256=file_digest(Path(__file__)),
        sessions=len(records),
        intervals=sum(len(record["intervals"]) for record in records.values()),
        all_baselines_reproduced=True,
        all_U_VAD_counts_reproduced=True,
        max_unmeasured_interval_s=max(
            interval["unmeasured_s"] for record in records.values() for interval in record["intervals"]
        ),
        word_boundary_sessions=sum(record["word_boundary_available"] for record in records.values()),
        input_groups={
            "/".join((key[0], key[1], key[2])): dict(
                input_fingerprint=record["input_fingerprint"],
                baseline_summary_sha256=record["baseline_summary_sha256"],
                U_VAD_summary_sha256=record["U_VAD_summary_sha256"],
                reference_words_sha256=record["reference_words_sha256"],
            )
            for key, record in records.items()
        },
        artifacts={
            str(path.relative_to(destination)): file_digest(path)
            for path in sorted(destination.rglob("*"))
            if path.is_file() and path.name != "provenance.json"
        },
    )
    dump(destination / "provenance.json", provenance)
    print(
        json.dumps(
            dict(decision=verdict, comparisons=comparisons, resources=resource_summary),
            ensure_ascii=False,
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
