"""Build report tables (markdown + CSV) and the summary figure from collect.py output.

usage: python build_tables.py ALL_ROWS.csv OUT_DIR
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

rows = list(csv.DictReader(open(sys.argv[1])))
out = Path(sys.argv[2])
(out / "data").mkdir(parents=True, exist_ok=True)
(out / "figures").mkdir(parents=True, exist_ok=True)
F = lambda v: float(v) if v not in ("", None) else None
DS = ["aishell4-test", "alimeeting-test", "ami-ihm", "ami-sdm", "davidai-test", "aishell4-test-mean8", "alimeeting-test-mean8"]
NAME = {"aishell4-test": "AISHELL-4", "alimeeting-test": "AliMeeting Test", "ami-ihm": "AMI-IHM", "ami-sdm": "AMI-SDM",
        "davidai-test": "DavidAI", "aishell4-test-mean8": "AISHELL-4（8 路平均）", "alimeeting-test-mean8": "AliMeeting Test（8 路平均）"}
SYS = {"V0": "V0", "m0": "M0", "m1": "M1", "m2-thr0.4": "M2"}
MET = ["DER", "DER_miss", "DER_fa", "DER_conf", "cpWER", "tcpWER", "ORC_WER", "delta_cp", "DER_c0_all",
       "trunc_rate", "loop_rate", "spk_signed_err", "spk_abs_err", "spk_exact", "RTF"]

groups = defaultdict(list)
for r in rows:
    key = "V0" if r["system"] == "V0" else r["variant"]
    groups[(key, r["dataset"])].append(r)

summary = []
for (key, ds), rs in sorted(groups.items()):
    rec = {"system": SYS.get(key, key), "variant": key, "dataset": ds, "n_runs": len(rs),
           "run_ids": ";".join(r["run_id"] for r in rs), "result_paths": " | ".join(r["result_path"] for r in rs)}
    for m in MET:
        vals = [F(r.get(m)) for r in rs if F(r.get(m)) is not None]
        if vals:
            rec[m] = sum(vals) / len(vals)
            rec[m + "_min"], rec[m + "_max"] = min(vals), max(vals)
    summary.append(rec)
cols = []
for r in summary:
    cols += [k for k in r if k not in cols]
with open(out / "data/summary_by_system.csv", "w", newline="") as f:
    w = csv.DictWriter(f, cols)
    w.writeheader()
    for r in summary:
        w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
with open(out / "data/all_runs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0].keys()) + [k for r in rows for k in r if k not in rows[0]][:0])
    allcols = []
    for r in rows:
        allcols += [k for k in r if k not in allcols]
    w = csv.DictWriter(f, allcols)
    w.writeheader()
    w.writerows(rows)
S = {(r["variant"], r["dataset"]): r for r in summary}


def cell(key, ds, m, rng=False, nd=2):
    r = S.get((key, ds))
    if not r or m not in r:
        return "—"
    s = f"{r[m]:.{nd}f}"
    if rng and r["n_runs"] > 1:
        s += f" ({r[m + '_min']:.{nd}f}–{r[m + '_max']:.{nd}f})"
    return s


md = []
md.append("| 测试集 | 系统 | DER | 漏检 | 误检 | 混淆 | cpWER | tcpWER | ORC-WER | Δcp |")
md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for ds in DS:
    for key in ["V0", "m0", "m1", "m2-thr0.4"]:
        if (key, ds) not in S:
            continue
        md.append(f"| {NAME[ds]} | {SYS[key]} | " + " | ".join(cell(key, ds, m, rng=(key == 'V0' and m in ('DER', 'cpWER'))) for m in
                  ["DER", "DER_miss", "DER_fa", "DER_conf", "cpWER", "tcpWER", "ORC_WER", "delta_cp"]) + " |")
(out / "data/main_table.md").write_text("\n".join(md) + "\n")

md = ["| 测试集 | 系统 | 截断率 | 循环率 | 说话人数误差（有符号） | 说话人数误差（绝对） | 说话人数完全正确比例 | RTF |", "|---|---|---:|---:|---:|---:|---:|---:|"]
for ds in DS:
    for key in ["V0", "m0", "m1", "m2-thr0.4"]:
        if (key, ds) not in S:
            continue
        md.append(f"| {NAME[ds]} | {SYS[key]} | " + " | ".join(cell(key, ds, m) for m in ["trunc_rate", "loop_rate", "spk_signed_err", "spk_abs_err", "spk_exact"]) + f" | {cell(key, ds, 'RTF', nd=3)} |")
(out / "data/diag_table.md").write_text("\n".join(md) + "\n")

md = ["| 测试集 | 阈值 | 平均全局说话人数误差（有符号） | DER | 混淆 | cpWER | Δcp |", "|---|---:|---:|---:|---:|---:|---:|"]
for ds in ["aishell4-test", "alimeeting-test", "ami-ihm", "ami-sdm", "davidai-test"]:
    for t in ["0.1", "0.2", "0.3", "0.4"]:
        k = f"m2-thr{t}"
        if (k, ds) in S:
            md.append(f"| {NAME[ds]} | {t}{'（预设）' if t == '0.4' else ''} | {cell(k, ds, 'spk_signed_err')} | {cell(k, ds, 'DER')} | {cell(k, ds, 'DER_conf')} | {cell(k, ds, 'cpWER')} | {cell(k, ds, 'delta_cp')} |")
(out / "data/m2_threshold_sensitivity.md").write_text("\n".join(md) + "\n")

# figure: DER and cpWER per public set
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

pub = ["aishell4-test", "alimeeting-test", "ami-ihm", "ami-sdm", "davidai-test"]
labels = ["AISHELL-4", "AliMeeting", "AMI-IHM", "AMI-SDM", "DavidAI"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
colors = {"V0": "#4C72B0", "m0": "#DD8452", "m2-thr0.4": "#55A868"}
for ax, m, title in [(axes[0], "DER", "DER (collar 0.25 s, overlap excluded)"), (axes[1], "cpWER", "cpWER")]:
    for i, key in enumerate(["V0", "m0", "m2-thr0.4"]):
        xs = [j + (i - 1) * 0.27 for j in range(len(pub))]
        ys = [S[(key, d)][m] if (key, d) in S else 0 for d in pub]
        ax.bar(xs, ys, 0.27, label={"V0": "V0 VibeVoice (seed mean)", "m0": "M0 MOSS whole", "m2-thr0.4": "M2 MOSS 90 s + CAM++"}[key], color=colors[key])
        if key == "V0":
            for x, d in zip(xs, pub):
                r = S[(key, d)]
                ax.plot([x, x], [r[m + "_min"], r[m + "_max"]], color="black", lw=1)
    ax.set_xticks(range(len(pub)))
    ax.set_xticklabels(labels)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
axes[0].legend(fontsize=8)
fig.text(0.5, -0.02, "M1 (90 s windows, no linking) omitted: DER 42-92, cpWER 81-179.", ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(out / "figures/der_cpwer_by_system.png", dpi=150, bbox_inches="tight")
print("ok")
