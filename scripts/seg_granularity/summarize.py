"""会话级 paired bootstrap、固定判定与中文研究线报告。"""

import argparse
import collections
import csv
import json
import resource
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from core import FA_DEFINITION, rates
from identity import canonical_digest

TERMS = ("reference", "miss", "FA", "conf")
VARIANTS = ("U-oracle", "U-VAD", "U-align")


def load_groups(root):
    groups = collections.defaultdict(list)
    fingerprints = set()
    input_fingerprints = {}
    for path in sorted((root / "output").glob("*/*/*/*/*/summary.json")):
        value = json.loads(path.read_text())
        if value.get("implementation_version") != "20261218-v3" or not value.get("run_fingerprint"):
            raise ValueError(f"Unverified result generation: {path}")
        if value.get("FA_definition") != FA_DEFINITION or any(
            record.get("FA_definition") != FA_DEFINITION for record in value.get("records", [])
        ):
            raise ValueError(f"Unverified FA definition: {path}")
        if not value.get("result_fingerprint") or not value.get("cp_invariant"):
            raise ValueError(f"Missing result identity or cp validation: {path}")
        input_fingerprint = value.get("input_fingerprint")
        if not input_fingerprint or value["result_fingerprint"] != canonical_digest(
            [input_fingerprint, value["variant"]]
        ):
            raise ValueError(f"Invalid input/result identity: {path}")
        group_key = tuple(value[key] for key in ("dataset", "model", "repeat", "language"))
        if group_key in input_fingerprints and input_fingerprints[group_key] != input_fingerprint:
            raise ValueError(f"Cross-variant input identity mismatch: {path}")
        input_fingerprints[group_key] = input_fingerprint
        fingerprints.add(value["run_fingerprint"])
        groups[(value["dataset"], value["model"], value["variant"])].append(value)
    if len(fingerprints) != 1:
        raise ValueError("Mixed or empty runtime identities")
    return groups


def records(groups, language="all"):
    result = {}
    for group in groups:
        if language != "all" and group["language"] != language:
            continue
        for item in group["records"]:
            key = (group["repeat"], group["language"], item["id"])
            if key in result:
                raise ValueError("Duplicate physical-session/repeat record")
            result[key] = item
    return result


def interval(values):
    return [float(item) for item in np.percentile(values, [2.5, 97.5])]


def paired_bootstrap(baseline, treatment, seed=20261218):
    if set(baseline) != set(treatment):
        raise ValueError("Paired session/repeat coverage mismatch")
    clustered = collections.defaultdict(lambda: [np.zeros(4), np.zeros(4)])
    for key in sorted(baseline):
        left, right = baseline[key], treatment[key]
        if left["cp"] is None or right["cp"] is None:
            raise ValueError("Mandatory official cp coverage is incomplete")
        if abs(left["reference"] - right["reference"]) > 0.00005:
            raise ValueError("Reference denominator changed")
        if left["transcript_sha256"] != right["transcript_sha256"] or left["cp"] != right["cp"]:
            raise ValueError("Timing-only cp invariance failed")
        cluster = clustered[(key[1], key[2])]
        cluster[0] += np.array([left[term] for term in TERMS])
        cluster[1] += np.array([right[term] for term in TERMS])
    arrays = np.array([clustered[key] for key in sorted(clustered)])
    if not len(arrays):
        raise ValueError("Empty paired sample")
    rng = np.random.default_rng(seed)
    samples = []
    for offset in range(0, 10000, 128):
        indices = rng.integers(0, len(arrays), size=(min(128, 10000 - offset), len(arrays)))
        totals = arrays[indices].sum(axis=1)
        left_der = 100 * totals[:, 0, 1:].sum(axis=1) / totals[:, 0, 0]
        right_der = 100 * totals[:, 1, 1:].sum(axis=1) / totals[:, 1, 0]
        miss_delta = 100 * (totals[:, 1, 1] / totals[:, 1, 0] - totals[:, 0, 1] / totals[:, 0, 0])
        samples.append(np.stack([left_der, right_der, 100 * (1 - right_der / left_der), miss_delta], axis=1))
    samples = np.concatenate(samples)
    left = rates({term: float(value) for term, value in zip(TERMS, arrays[:, 0].sum(axis=0), strict=True)})
    right = rates({term: float(value) for term, value in zip(TERMS, arrays[:, 1].sum(axis=0), strict=True)})
    return dict(
        sessions=len(arrays),
        requests=len(baseline),
        A=left,
        B=right,
        gain=100 * (1 - right["DER"] / left["DER"]),
        miss_delta=right["miss"] - left["miss"],
        A_CI=interval(samples[:, 0]),
        B_CI=interval(samples[:, 1]),
        gain_CI=interval(samples[:, 2]),
        miss_delta_CI=interval(samples[:, 3]),
    )


def corpus_summary(values):
    total = {term: sum(item[term] for item in values.values()) for term in TERMS}
    segment_count = sum(item["segments"] for item in values.values())
    attempts = sum(item["attempts"] for item in values.values())
    successes = sum(item["successes"] for item in values.values())
    aligned_seconds = sum(item["aligned_audio_seconds"] for item in values.values())
    attempted_seconds = sum(item.get("attempted_audio_seconds", 0) for item in values.values())
    cp = collections.defaultdict(lambda: dict(numerator=0, denominator=0, requests=0))
    fallbacks = collections.Counter()
    for item in values.values():
        fallbacks.update(item["fallback"])
        if item["cp"] is not None and item["cp"].get("official_included", True):
            score = item["cp"]
            cp[score["metric"]]["numerator"] += score["numerator"]
            cp[score["metric"]]["denominator"] += score["denominator"]
            cp[score["metric"]]["requests"] += 1
    for item in cp.values():
        item["rate"] = 100 * item["numerator"] / item["denominator"] if item["denominator"] else None
    return dict(
        **rates(total),
        totals=total,
        segments=segment_count,
        mean_segment_s=sum(item["segment_seconds"] for item in values.values()) / segment_count if segment_count else 0,
        attempts=attempts,
        successes=successes,
        alignment_coverage=100 * successes / attempts if attempts else None,
        aligned_audio_seconds=aligned_seconds,
        fallback=dict(fallbacks),
        cp=dict(cp),
        attempted_audio_seconds=attempted_seconds,
        alignment_time_coverage=100 * aligned_seconds / attempted_seconds if attempted_seconds else None,
        FA_breakdown={
            key: 100 * sum(item["FA_breakdown"][key] for item in values.values()) / total["reference"]
            for key in ("interior", "edge", "other")
        },
    )


def reference_summary(groups):
    seen = set()
    samples = collections.defaultdict(lambda: dict(gaps=[], lengths=[], sessions=0))
    for group in groups:
        for record in group["records"]:
            key = (group["dataset"], record["id"])
            if key in seen:
                continue
            seen.add(key)
            for scope in ("all", group["language"]):
                sample = samples[(group["dataset"], scope)]
                sample["gaps"].extend(record["reference_gaps"])
                sample["lengths"].extend(record["reference_lengths"])
                sample["sessions"] += 1
    return [
        {
            "dataset": dataset,
            "language": language,
            "sessions": sample["sessions"],
            "gaps": len(sample["gaps"]),
            "segments": len(sample["lengths"]),
            "gap_p5_p50_p95_s": [float(value) for value in np.percentile(sample["gaps"], [5, 50, 95])],
            "min_gap_s": min(sample["gaps"]),
            "mean_segment_s": float(np.mean(sample["lengths"])),
        }
        for (dataset, language), sample in sorted(samples.items())
    ]


def decision(comparisons, missing):
    if missing:
        return "待定：必需结果尚未齐全，禁止作完整判定"
    values = {
        (item["dataset"], item["variant"]): item
        for item in comparisons
        if item["model"] == "M0" and item["language"] == "all"
    }
    for variant in ("U-VAD", "U-align"):
        if all(
            values[(dataset, variant)]["gain"] >= 15
            and values[(dataset, variant)]["gain_CI"][0] > 0
            and values[(dataset, variant)]["miss_delta"] <= 1
            for dataset in ("DAIS-2", "DavidAI")
        ):
            return f"继续做模型侧：{variant} 在两集上均达到预定门槛"
    if any(values[(dataset, "U-oracle")]["gain"] < 10 for dataset in ("DAIS-2", "DavidAI")):
        return "不做模型侧：至少一集 U-oracle 收益 <10%"
    if all(
        values[(dataset, variant)]["gain"] < 5 and values[(dataset, variant)]["miss_delta"] > 0
        for dataset in ("DAIS-2", "DavidAI")
        for variant in ("U-VAD", "U-align")
    ):
        return "不做模型侧：部署型上限都被 miss 增加抵消到 <5%"
    return "待定：未同时满足继续或不做模型侧的预定条件"


def formatted_ci(value, bounds):
    return f"{value:.3f} [{bounds[0]:.3f}, {bounds[1]:.3f}]"


def cp_text(summary):
    return "; ".join(
        f"{metric}={values['rate']:.4f}"
        for metric, values in sorted(summary["cp"].items())
        if values["rate"] is not None
    )


def markdown_report(destination, result):
    lines = [
        "# diarization 段粒度对齐第 0 阶段（研究线）",
        "",
        f"更新时间：{result['created_at_pst']}。",
        "",
        f"**判定：{result['decision']}。**",
        "",
        "本阶段只读既有输出，无重解码、无训练；后处理结果只作研究线附表，不进入模型解码主表。",
        "所有错误率的收益均为 `1 − B/A`；表中错误率与收益单位为 %，miss 增量为 pp。"
        "方括号为会话级 paired bootstrap 10000 次的 percentile 95% CI，"
        "r1/r2 按同一物理会话聚类，随机种子 20261218。",
        "",
        "## 两集主表（A = M0）",
        "",
        "| 集合 | 变体 | A DER [95% CI] | B DER [95% CI] | 收益 1 − B/A [95% CI] |"
        " B miss / FA / conf | miss 增量 pp | 段数 | 平均段长 s |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in result["comparisons"]:
        if item["model"] != "M0" or item["language"] != "all":
            continue
        summary = item["summary"]
        lines.append(
            f"| {item['dataset']} | {item['variant']} | {formatted_ci(item['A']['DER'], item['A_CI'])}"
            f" | {formatted_ci(item['B']['DER'], item['B_CI'])} | {formatted_ci(item['gain'], item['gain_CI'])}"
            f" | {item['B']['miss']:.3f} / {item['B']['FA']:.3f} / {item['B']['conf']:.3f}"
            f" | {item['miss_delta']:+.3f} | {summary['segments']} | {summary['mean_segment_s']:.3f} |"
        )
    lines += [
        "",
        "段数按 r1+r2 的请求累计；平均段长按总 activity 时长/总段数计算，不把两次重复当成两倍物理会话。"
        "完整逐语言表及 A = PX、M0-HF 附表见 `comparisons.csv` 与 `results.json`。",
        "",
        "## 原始 A 与 FA 拆分",
        "",
        "| 集合 | A | DER / miss / FA / conf | FA 段内停顿 / 首尾或原始段外 / 其他 |"
        " 官方 cp 或 cpWER（各变体严格不变） |",
        "| --- | --- | --- | --- | --- |",
    ]
    for item in result["baselines"]:
        if item["language"] != "all":
            continue
        summary = item["summary"]
        parts = summary["FA_breakdown"]
        lines.append(
            f"| {item['dataset']} | {item['model']} | {summary['DER']:.3f} / {summary['miss']:.3f}"
            f" / {summary['FA']:.3f} / {summary['conf']:.3f} | {parts['interior']:.3f} / {parts['edge']:.3f}"
            f" / {parts['other']:.3f} | {cp_text(summary)} |"
        )
    lines += [
        "",
        "FA 拆分按 hypothesis 段边界：同一 hypothesis 段内，参考第一次与最后一次语音相交之间的静音"
        "为段内停顿；其余参考无语音的 FA 为贴段首尾（无参考相交的段也归此类）；"
        "参考有语音时多报说话人为其他，不跨 hypothesis 段连接。"
        "三项与原始 scorer FA 对齐，不把全部非停顿都解释为幻觉。",
        "",
        "## 参考段粒度",
        "",
        "| 集合 | 会话数 | 相邻同说话人 gap p5 / p50 / p95 s | 平均段长 s |",
        "| --- | --- | --- | --- |",
    ]
    for item in result["reference"]:
        if item["language"] == "all":
            lines.append(
                f"| {item['dataset']} | {item['sessions']} | "
                f"{' / '.join(f'{value:.6f}' for value in item['gap_p5_p50_p95_s'])}"
                f" | {item['mean_segment_s']:.6f} |"
            )
    lines += [
        "",
        "## 对齐覆盖率与英文归一化对照",
        "",
        "对齐失败、uroman letter 覆盖不足、空归一化、非法或缺失词时间戳的条目保留原段，不剔除。"
        "完整逐语言成功段数、覆盖率、失败原因、DER 及 en 的 U-align-E0 对照见 `alignment-coverage.csv`。",
        "",
        "## cp 不变检查与实现边界",
        "",
        "每个源重新计算一次官方 cp / 原 HF normalizer + MeetEval cpWER，必须复现已有基线。"
        "后处理只改变 RTTM activity，逻辑 transcript sidecar 的原文、顺序及 speaker 不动；"
        "每个变体以 SHA-256 守卫文本评分输入与 A 完全相同，cp 原始分子/分母也必须逐条一致。"
        "此处不声称 tcpWER 不变，不把归一化后的时间碎片作为新的 ASR 解码输出。",
        "",
        "U-oracle 不可部署：按参考全局无语音 gap ≥0.2 s 切开并收紧首尾。"
        "U-VAD 固定 E0 P1 α=0.3、静音 ≥0.2 s；U-align 固定 MMS_FA + uroman、"
        "词间 gap ≥0.2 s、每侧补 0.2 s。详细预注册口径在 `scripts/README.md`，不根据测试结果调参或改判定。",
        "",
        "## 成本与来源",
        "",
        f"分析输出记账 CPU：{result['analysis_cpu_hours']:.6f} CPU·h；"
        "GPU 对齐实际成本与资源时间线见 `provenance.json`。"
        "输入传输、依赖准备和早期失败诊断另记，不将未测量开销冒充精确值。",
        "",
        "代码 base commit、依赖版本、固定输入摘要、空闲资源检查、测试和 reviewer 记录见 `provenance.json`。"
        "没有使用 EUR 资源，没有新开 pool；仅按授权临时 resume/pause E4，没有写入 token 或 SAS。",
    ]
    if result["missing"]:
        lines += ["", "## 尚缺结果", "", *[f"- {value}" for value in result["missing"]]]
    (destination / "README.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    groups = load_groups(args.root)
    missing, baselines, comparisons, coverage = [], [], [], []
    for dataset, models, languages in (
        (
            "DAIS-2",
            ("M0", "PX"),
            (
                "all",
                *sorted(
                    {key["language"] for values in groups.values() for key in values if key["dataset"] == "DAIS-2"}
                ),
            ),
        ),
        ("DavidAI", ("M0", "PX", "M0-HF"), ("all",)),
    ):
        for model in models:
            baseline_groups = groups.get((dataset, model, "A"), [])
            if not baseline_groups:
                missing.append(f"{dataset}/{model}/A")
                continue
            for language in languages:
                baseline = records(baseline_groups, language)
                expected = (1413 if dataset == "DAIS-2" else 45) * (1 if model == "M0-HF" else 2)
                if language == "all" and len(baseline) != expected:
                    missing.append(f"{dataset}/{model}/A 覆盖 {len(baseline)}/{expected}")
                baselines.append(
                    dict(dataset=dataset, model=model, language=language, summary=corpus_summary(baseline))
                )
                for variant in (*VARIANTS, "U-align-E0"):
                    treatment_groups = groups.get((dataset, model, variant), [])
                    treatment = records(treatment_groups, language)
                    if variant == "U-align-E0" and dataset == "DAIS-2" and language != "en":
                        continue
                    if not treatment or set(treatment) != set(baseline):
                        if language == "all" and variant in VARIANTS:
                            missing.append(f"{dataset}/{model}/{variant}")
                        if dataset == "DAIS-2" and language == "en" and variant == "U-align-E0":
                            missing.append(f"{dataset}/{model}/en/{variant}")
                        continue
                    comparison = paired_bootstrap(baseline, treatment)
                    summary = corpus_summary(treatment)
                    comparison.update(dataset=dataset, model=model, language=language, variant=variant, summary=summary)
                    comparisons.append(comparison)
                    if variant.startswith("U-align"):
                        coverage.append(
                            dict(
                                dataset=dataset,
                                model=model,
                                language=language,
                                variant=variant,
                                attempts=summary["attempts"],
                                successes=summary["successes"],
                                coverage_percent=summary["alignment_coverage"],
                                DER=summary["DER"],
                                time_coverage_percent=summary["alignment_time_coverage"],
                                aligned_audio_hours=summary["aligned_audio_seconds"] / 3600,
                                fallback=json.dumps(summary["fallback"], ensure_ascii=False, sort_keys=True),
                            )
                        )
    reference = reference_summary(
        [value for key, values in groups.items() if key[1:] == ("M0", "A") for value in values]
    )
    result = dict(
        created_at_pst=datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S PST"),
        comparisons=comparisons,
        baselines=baselines,
        reference=reference,
        missing=missing,
        analysis_cpu_hours=sum(
            group["cpu_s"] + group.get("children_cpu_s", 0) for values in groups.values() for group in values
        )
        / 3600,
    )
    result["decision"] = decision(comparisons, missing)
    args.destination.mkdir(parents=True, exist_ok=True)
    (args.destination / "results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    flat = []
    for item in comparisons:
        row = {
            key: item[key]
            for key in ("dataset", "model", "language", "variant", "sessions", "requests", "gain", "miss_delta")
        }
        for prefix in ("A", "B"):
            row.update({f"{prefix}_{key}": value for key, value in item[prefix].items()})
            row.update(
                {
                    f"{prefix}_DER_CI_{side}": value
                    for side, value in zip(("low", "high"), item[f"{prefix}_CI"], strict=True)
                }
            )
        row.update(
            gain_CI_low=item["gain_CI"][0],
            gain_CI_high=item["gain_CI"][1],
            segments=item["summary"]["segments"],
            mean_segment_s=item["summary"]["mean_segment_s"],
            cp=cp_text(item["summary"]),
        )
        flat.append(row)
    for name, rows in (("comparisons.csv", flat), ("alignment-coverage.csv", coverage)):
        if rows:
            with (args.destination / name).open("w") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    markdown_report(args.destination, result)
    print(
        json.dumps(
            dict(
                decision=result["decision"],
                comparisons=len(comparisons),
                missing=missing,
                summary_elapsed_s=time.monotonic() - started,
                summary_cpu_s=resource.getrusage(resource.RUSAGE_SELF).ru_utime
                + resource.getrusage(resource.RUSAGE_SELF).ru_stime,
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
