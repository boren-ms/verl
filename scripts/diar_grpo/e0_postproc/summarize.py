"""Collect run_e0.py outputs into the E0 tables (markdown + CSV).

usage: summarize.py WORK_DIR OUT_DIR [--variants P0,P1,P2,P3,P4] [--b0-csv _protocol/data/b0/b0_baseline_per_seed.csv]
Writes OUT_DIR/summary_per_seed.csv, OUT_DIR/per_session.csv.gz, OUT_DIR/tables.md and checks P0 == B0.
"""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

DS = ["davidai-test", "ami-dev", "ami-ihm", "ami-sdm", "aishell4-test", "alimeeting-test", "alimeeting-eval"]
NAME = {
    "davidai-test": "DavidAI",
    "ami-dev": "AMI dev",
    "ami-ihm": "AMI-IHM",
    "ami-sdm": "AMI-SDM",
    "aishell4-test": "AISHELL-4",
    "alimeeting-test": "AliMeeting Test",
    "alimeeting-eval": "AliMeeting Eval",
}


def fmt(vals, nd=2):
    m = sum(vals) / len(vals)
    lo, hi = min(vals), max(vals)
    return f"{m:.{nd}f}" if hi - lo < 0.01 else f"{m:.{nd}f} [{lo:.{nd}f}–{hi:.{nd}f}]"


def mean(v):
    return sum(v) / len(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--variants", default="P0,P1,P2,P3,P4")
    ap.add_argument("--b0-csv", type=Path)
    ap.add_argument(
        "--sens-datasets",
        default="davidai-test,ami-dev",
        help="datasets for the sensitivity table (every variant directory found is listed)",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    variants = args.variants.split(",")
    rows, per, sens = [], [], []
    sens_ds = args.sens_datasets.split(",")
    for a in sorted((args.work / "out").glob("*/*/*/analysis.json")):
        v = a.parent.name
        if v not in variants:
            if a.parent.parent.name in sens_ds:
                d = json.loads(a.read_text())
                d.pop("rl", None)
                d.pop("stats")
                sens.append(d)
            continue
        d = json.loads(a.read_text())
        rl = d.pop("rl", None)
        st = d.pop("stats")
        if rl:
            r = next(iter(rl.values()))["rl_scorer"]
            d.update(rl_wer=r["WER"], rl_wder=r["WDER"], rl_der=r["DER"])
        d.update(
            {f"pp_{k}": st[k] for k in ("seg_in", "seg_out", "split_segments", "kept_no_voice", "kept_align_fail")}
        )
        rows.append(d)
        with open(a.parent / "per_session.csv") as fh:
            per.extend(csv.DictReader(fh))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.out / "summary_per_seed.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (DS.index(r["dataset"]), r["variant"], r["run"])))
    with gzip.open(args.out / "per_session.csv.gz", "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per[0]))
        w.writeheader()
        w.writerows(per)

    g = defaultdict(list)
    for r in rows:
        g[(r["dataset"], r["variant"])].append(r)
    lines = []
    # P0 reproduction check
    if args.b0_csv:
        lines += [
            "### P0 与 B0 对照（逐 seed）",
            "",
            "| 数据集 | run | B0 DER c0.25 | P0 | B0 FA | P0 | B0 DER c0 | P0 | B0 cpWER | P0 | 一致 |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for b in csv.DictReader(open(args.b0_csv)):
            p = [r for r in g.get((b["dataset"], "P0"), []) if r["run"] == b["run"]]
            if not p:
                continue
            p = p[0]
            ok = all(
                abs(float(b[k]) - p[kk]) < 0.006
                for k, kk in (("DER_c25", "c25_der"), ("fa_c25", "c25_fa"), ("DER_c0", "c0_der"), ("cpWER", "cpwer"))
            )
            lines.append(
                f"| {NAME[b['dataset']]} | s{b['run'].split('-s')[1][0]} | {float(b['DER_c25']):.3f} | {p['c25_der']:.3f} | "
                f"{float(b['fa_c25']):.3f} | {p['c25_fa']:.3f} | {float(b['DER_c0']):.3f} | {p['c0_der']:.3f} | "
                f"{float(b['cpWER']):.3f} | {p['cpwer']:.3f} | {'是' if ok else '**否**'} |"
            )
        lines.append("")
    # main table
    lines += [
        "### 主表：DER c0.25 不含重叠（2 seed 均值 [范围]，%）",
        "",
        "| 数据集 | 变体 | DER | miss | FA | conf | ΔDER | ΔFA | Δmiss | 段数 | 平均段长 s | FA 中 <2 s 区间占比 | FA 中段内停顿占比 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for ds in DS:
        if (ds, "P0") not in g:
            continue
        base = g[(ds, "P0")]
        for v in variants:
            rs = g.get((ds, v))
            if not rs:
                continue
            f = lambda k: [r[k] for r in sorted(rs, key=lambda r: r["run"])]  # noqa: E731
            fb = lambda k: [r[k] for r in sorted(base, key=lambda r: r["run"])]  # noqa: E731
            dd = lambda k: [a - b for a, b in zip(f(k), fb(k))]  # noqa: E731
            bold = "**" if ds == "davidai-test" else ""
            lines.append(
                f"| {NAME[ds]} | {v} | {bold}{fmt(f('c25_der'))}{bold} | {fmt(f('c25_miss'))} | {fmt(f('c25_fa'))} | "
                f"{fmt(f('c25_conf'))} | {mean(dd('c25_der')):+.2f} | {mean(dd('c25_fa')):+.2f} | {mean(dd('c25_miss')):+.2f} | "
                f"{mean(f('hyp_segments')):.0f} | {mean(f('mean_seg_s')):.2f} | {mean(f('fa_lt2_share')):.0f}% | "
                f"{mean(f('fa_interior_share')):.0f}% |"
            )
    lines += [
        "",
        "### 附表：DER c0 含重叠，以及 WER / ORC-WER / cpWER / tcpWER（2 seed 均值，%）",
        "",
        "| 数据集 | 变体 | DER c0 | miss | FA | conf | WER | ORC-WER | cpWER | tcpWER c5 | RL WER | RL WDER |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for ds in DS:
        for v in variants:
            rs = g.get((ds, v))
            if not rs:
                continue
            f = lambda k: [r[k] for r in rs]  # noqa: E731
            rl = f"{mean(f('rl_wer')):.2f} | {mean(f('rl_wder')):.2f}" if "rl_wer" in rs[0] else "— | —"
            lines.append(
                f"| {NAME[ds]} | {v} | {fmt(f('c0_der'))} | {mean(f('c0_miss')):.2f} | {mean(f('c0_fa')):.2f} | "
                f"{mean(f('c0_conf')):.2f} | {mean(f('wer')):.2f} | {mean(f('orcwer_greedy')):.2f} | {mean(f('cpwer')):.2f} | "
                f"{mean(f('tcpwer_collar5')):.2f} | {rl} |"
            )
    lines += [
        "",
        "### 后处理统计（2 seed 合计）",
        "",
        "| 数据集 | 变体 | 输入段数 | 输出段数 | 被切开的段 | 无有声帧保留原样 | 对齐失败保留原样 |",
        "|---|---|---|---|---|---|---|",
    ]
    for ds in DS:
        for v in variants:
            rs = g.get((ds, v))
            if not rs:
                continue
            s = lambda k: sum(r[k] for r in rs)  # noqa: E731
            lines.append(
                f"| {NAME[ds]} | {v} | {s('pp_seg_in')} | {s('pp_seg_out')} | {s('pp_split_segments')} | "
                f"{s('pp_kept_no_voice')} | {s('pp_kept_align_fail')} |"
            )
    # residual FA split for the main variants and the sensitivity grid
    gs = defaultdict(list)
    for r in rows + sens:
        gs[(r["dataset"], r["variant"])].append(r)

    def order(v):
        return (v.split("@")[0], v)

    lines += [
        "",
        "### 剩余 FA 拆分与参数敏感性（2 seed 均值；c0.25 不含重叠近似口径，pp）",
        "",
        "段内停顿 = 同一预测段内、两侧都是该说话人的参考静音（没切开）；边界 = 贴着预测段首尾的参考静音（边界偏移）。",
        "近似口径与 md-eval FA 的差 ≤0.01pp。带 @ 的变体为敏感性分析：a=α（VAD 阈值位置），s=最小切分间隔 s，"
        "p=每侧补边 s，r=按段相对阈值 dB。",
        "",
        "| 数据集 | 变体 | DER c0.25 | miss | FA | 其中段内停顿 | 其中边界 | conf | 段数 | 平均段长 s |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for ds in sens_ds:
        for v in sorted({k[1] for k in gs if k[0] == ds}, key=order):
            rs = gs[(ds, v)]
            f = lambda k: mean([r[k] for r in rs])  # noqa: E731
            lines.append(
                f"| {NAME[ds]} | {v} | {f('c25_der'):.2f} | {f('c25_miss'):.2f} | {f('c25_fa'):.2f} | "
                f"{f('fa25_interior_pp'):.2f} | {f('fa25_edge_pp'):.2f} | {f('c25_conf'):.2f} | "
                f"{f('hyp_segments'):.0f} | {f('mean_seg_s'):.2f} |"
            )
    keys2 = list(dict.fromkeys(k for r in sens for k in r))
    if sens:
        with open(args.out / "sensitivity_per_seed.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys2)
            w.writeheader()
            w.writerows(sorted(sens, key=lambda r: (r["dataset"], r["variant"], r["run"])))
    (args.out / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
