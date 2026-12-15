"""从已归档的 JSON 生成中文报告表格，不重新打分。"""

import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
VARIANTS = ("H2", "H4", "H8", "Hall")
CORPORA = ("earnings21", "earnings22", "coraal")
NAMES = {"earnings21": "Earnings21", "earnings22": "Earnings22", "coraal": "CORAAL", "mean": "三集等权均值"}


def load(name):
    return json.loads((ROOT / name).read_text())


def table(headers, rows):
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
        + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    )


def interval(values):
    return f"[{values[0]:+.4f}, {values[1]:+.4f}]"


def run():
    legacy = {variant: load(f"legacy-{variant}.json") for variant in VARIANTS}
    online = {variant: load(f"collect-{variant}.json") for variant in VARIANTS}
    content = {variant: load(f"content-{variant}.json") for variant in VARIANTS}
    bootstrap = {variant: load(f"bootstrap-{variant}.json") for variant in VARIANTS[1:]}
    jobs = {variant: load(f"job-{variant}.json") for variant in VARIANTS}
    sections = []
    rows = []
    summary = {"main": {}, "jobs": jobs, "content": {}, "audit": {}}
    for variant in VARIANTS:
        summary["main"][variant] = {}
        for corpus in (*CORPORA, "mean"):
            baseline = legacy["H2"]["mean_wer_pct"] if corpus == "mean" else legacy["H2"]["corpora"][corpus]["wer_pct"]
            value = (
                legacy[variant]["mean_wer_pct"] if corpus == "mean" else legacy[variant]["corpora"][corpus]["wer_pct"]
            )
            gain = 100 * (1 - value / baseline)
            bounds = [0, 0] if variant == "H2" else bootstrap[variant][corpus]["ci95_pp"]
            rows.append(
                [
                    variant,
                    NAMES[corpus],
                    f"{baseline:.4f} → {value:.4f}（收益 {gain:+.3f}%）",
                    f"{value - baseline:+.4f}",
                    interval(bounds),
                ]
            )
            summary["main"][variant][corpus] = {
                "wer_pct": value,
                "gain_pct": gain,
                "delta_pp": value - baseline,
                "ci95_pp": bounds,
            }
    sections.append(
        "## 主表\n\n" + table(["档位", "数据集", "WER A → B（%）", "Δpp（B−A）", "配对 bootstrap 95% CI（pp）"], rows)
    )

    rows = []
    for variant in VARIANTS:
        for corpus in CORPORA:
            baseline = legacy["H2"]["corpora"][corpus]
            value = legacy[variant]["corpora"][corpus]
            entries = []
            for key in ("n_del", "n_sub", "n_ins"):
                count, reference = value[key], value["n_ref"]
                delta = count - baseline[key]
                entries.append(f"{count:,}（{100 * count / reference:.4f}%；Δ{delta:+,}）")
            rows.append([variant, NAMES[corpus], *entries, f"{value['n_err']:,}", f"{value['n_ref']:,}"])
        totals = {
            key: sum(legacy[variant]["corpora"][corpus][key] for corpus in CORPORA)
            for key in ("n_del", "n_sub", "n_ins", "n_err", "n_ref")
        }
        rows.append(
            [
                variant,
                "计数合计（非主指标）",
                *[f"{totals[key]:,}" for key in ("n_del", "n_sub", "n_ins", "n_err", "n_ref")],
            ]
        )
    sections.append(
        "## 删替插\n\n" + table(["档位", "数据集", "删除 D", "替换 S", "插入 I", "错误总数", "参考词数"], rows)
    )

    rows, history_rows = [], []
    for variant in VARIANTS:
        summary["audit"][variant] = {}
        for corpus in CORPORA:
            value = online[variant]["corpora"][corpus]
            dist = value["distributions"]
            tokens = dist["context_tokens"]
            prompt = dist["prompt_tokens"]
            rows.append(
                [
                    variant,
                    NAMES[corpus],
                    f"{tokens['mean']:.1f}",
                    *[f"{tokens[key]:.0f}" for key in ("p50", "p95", "p99", "max")],
                    f"{prompt['p95']:.0f} / {prompt['max']:.0f}",
                    f"{value['trimmed_segments']:,}/{value['audit_segments']:,}"
                    f"（{100 * value['trimmed_segment_fraction']:.2f}%）",
                ]
            )
            requested, retained, dropped = [
                dist[key]
                for key in ("requested_history_segments", "retained_history_segments", "dropped_history_segments")
            ]
            history_rows.append(
                [
                    variant,
                    NAMES[corpus],
                    f"{requested['mean']:.1f}/{requested['max']:.0f}",
                    f"{retained['mean']:.1f}",
                    *[f"{retained[key]:.0f}" for key in ("p50", "p95", "p99", "max")],
                    f"{dropped['mean']:.2f}/{value['mean_dropped_if_trimmed']:.2f}",
                ]
            )
            summary["audit"][variant][corpus] = {
                key: value[key]
                for key in (
                    "audit_segments",
                    "trimmed_segments",
                    "trimmed_segment_fraction",
                    "mean_dropped_if_trimmed",
                    "distributions",
                    "retained_histogram",
                )
            }
    sections.append(
        "## 实际上下文 token\n\n"
        + table(
            ["档位", "数据集", "均值", "p50", "p95", "p99", "最大值", "完整 prompt p95/最大值", "被裁剪段/全部段"], rows
        )
    )
    sections.append(
        "## 实际历史段数\n\n"
        + table(
            [
                "档位",
                "数据集",
                "请求均值/最大",
                "保留均值",
                "保留 p50",
                "保留 p95",
                "保留 p99",
                "保留最大",
                "平均裁掉段数（全体/被裁剪样本）",
            ],
            history_rows,
        )
    )

    hall_values = [online["Hall"]["corpora"][corpus] for corpus in CORPORA]
    hall_segments = sum(value["audit_segments"] for value in hall_values)
    hall_trimmed = sum(value["trimmed_segments"] for value in hall_values)
    hall_dropped = sum(
        value["audit_segments"] * value["distributions"]["dropped_history_segments"]["mean"] for value in hall_values
    )
    summary["hall_overall"] = {
        "segments": hall_segments,
        "trimmed": hall_trimmed,
        "trimmed_fraction": hall_trimmed / hall_segments,
        "mean_dropped_all": hall_dropped / hall_segments,
        "mean_dropped_if_trimmed": hall_dropped / hall_trimmed if hall_trimmed else 0,
        "max_requested": max(value["distributions"]["requested_history_segments"]["max"] for value in hall_values),
    }

    rows = []
    for variant in VARIANTS:
        summary["content"][variant] = {}
        for corpus in CORPORA:
            before = content["H2"]["corpora"][corpus]["metrics"]["fixed_h2_past"]
            value = content[variant]["corpora"][corpus]["metrics"]["fixed_h2_past"]
            assert before["k_ref"] == value["k_ref"]
            total_delta = value["total_errors"] - before["total_errors"]
            keyword_delta = value["k_errors"] - before["k_errors"]
            actual = content[variant]["corpora"][corpus]["metrics"]["actual_context"]
            rows.append(
                [
                    variant,
                    NAMES[corpus],
                    f"{value['k_ref']:,}（{100 * value['coverage_all_ref']:.2f}%）",
                    f"{value['k_errors']:,}（Δ{keyword_delta:+,}）",
                    f"{100 * keyword_delta / value['ref_all']:+.4f}",
                    f"{total_delta:+,}",
                    f"{100 * value['recall']:.3f}%",
                    f"{actual['copy_errors']:,}",
                ]
            )
            summary["content"][variant][corpus] = {
                "fixed_h2_past": value,
                "actual_context": actual,
                "delta_k_errors": keyword_delta,
                "delta_total_errors": total_delta,
            }
    sections.append(
        "## 历史覆盖内容词诊断\n\n"
        + table(
            [
                "档位",
                "数据集",
                "固定 H2 过往历史覆盖参考词",
                "覆盖词错误数",
                "覆盖词 Δpp",
                "全部错误 Δ计数",
                "覆盖词召回",
                "实际上下文复制风险标记",
            ],
            rows,
        )
    )

    rows = []
    for variant in VARIANTS:
        for corpus in CORPORA:
            value = content[variant]["corpora"][corpus]["metrics"]["actual_context"]
            rows.append(
                [
                    variant,
                    NAMES[corpus],
                    f"{100 * value['coverage_eligible_ref']:.2f}%",
                    f"{100 * value['coverage_all_ref']:.2f}%",
                    f"{value['k_errors']:,}",
                    f"{value['copy_errors']:,}",
                    f"{100 * value['recall']:.3f}%",
                ]
            )
    sections.append(
        "## 各档真实上下文覆盖（集合随轨迹变化，不能当作固定集合收益）\n\n"
        + table(
            ["档位", "数据集", "覆盖参考内容词", "覆盖全部参考词", "覆盖词错误数", "复制风险标记数", "覆盖词召回"], rows
        )
    )

    rows = []
    for variant in VARIANTS:
        values = [online[variant]["corpora"][corpus]["wer_pct"] for corpus in CORPORA]
        logged = jobs[variant]["online_logged_metrics"]
        rows.append(
            [
                variant,
                *[f"{value:.6f}" for value in values],
                f"{sum(values) / 3:.6f}",
                f"{100 * logged['val-core/coraal/macro_p_err/mean@1']:.6f}",
                f"{100 * logged['val-core/openlong/macro_p_err/mean@1']:.6f}",
            ]
        )
    sections.append(
        "## 当前 online 口径（仅附录，不与旧基线混算）\n\n"
        + table(
            [
                "档位",
                "Earnings21",
                "Earnings22",
                "CORAAL pooled",
                "三集 pooled 等权均值",
                "日志 CORAAL 八子集 macro",
                "日志 OpenLong macro",
            ],
            rows,
        )
    )
    rows = [
        [
            variant,
            f"{jobs[variant]['job_seconds'] / 60:.2f}",
            f"{jobs[variant]['job_gpu_hours']:.4f}",
            f"{legacy[variant]['elapsed_seconds'] / 60:.2f}",
        ]
        for variant in VARIANTS
    ]
    sections.append(
        "## 作业时间\n\n"
        + table(
            [
                "档位",
                "Ray 作业总时长（分钟，含加载与在线打分）",
                "作业占用 GPU 时（×8）",
                "旧 HF 离线打分分钟（2 CPU 进程）",
            ],
            rows,
        )
    )
    summary["job_gpu_hours"] = sum(job["job_gpu_hours"] for job in jobs.values())
    (ROOT / "tables.md").write_text("\n\n".join(sections) + "\n")
    (ROOT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print("已生成 tables.md 与 summary.json")


if __name__ == "__main__":
    run()
