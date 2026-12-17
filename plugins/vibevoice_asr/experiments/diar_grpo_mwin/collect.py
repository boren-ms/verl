"""Collect P3-E0 numbers: M0/M2 (HF, base-model-compare) + M1/M2/M3 (vLLM) into one CSV and a markdown table.

usage: python collect.py OUT_DIR [SYSTEM,SYSTEM,...]   (table order; default M0-HF,M2-HF,M1-vLLM,M2-vLLM,M3)
Reads base-model-compare rows from its data/all_runs.csv (M0, M2 = m2-thr0.4) and scores
produced by ../base_model_compare/score.py under $MWIN/scores/<system>/<dataset>/.
"""

import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

MWIN = Path(os.environ.get("MWIN", "/home/boren/data/mwin"))
BMC_CSV = Path(
    "/home/boren/code/asr-exp-results/reports/2026-12/base-model-compare-20261210/moss_vs_vibevoice_same_protocol/data/all_runs.csv"
)
BLOB = "az://orngwus2cresco/data/boren/data/verl/vibevoice_asr/diar-grpo-mwin"
DATASETS = ["davidai-test", "aishell4-test", "alimeeting-test", "ami-ihm", "ami-sdm"]
NAMES = {
    "davidai-test": "DavidAI",
    "aishell4-test": "AISHELL-4",
    "alimeeting-test": "AliMeeting Test",
    "ami-ihm": "AMI-IHM",
    "ami-sdm": "AMI-SDM",
}
M1_RUN = "mwin-moss-m1-vllm-20261210-r1"
M3_RUN = "mwin-moss-m3-vllm-20261210-r1"
M3B_RUN = "mwin-moss-m3b-vllm-20261210-r1"
SYSTEMS = {  # label: (score dir, run id, raw path)
    "M1-vLLM": ("m1-vllm", M1_RUN, f"{BLOB}/results/{M1_RUN}/"),
    "M2-vLLM": ("m2-vllm-thr0.4", M1_RUN, f"{BLOB}/results/{M1_RUN}/ + {BLOB}/link/{M1_RUN}/"),
    "M3": ("m3-vllm", M3_RUN, f"{BLOB}/results/{M3_RUN}/"),
    "M3b": ("m3b-vllm", M3B_RUN, f"{BLOB}/results/{M3B_RUN}/"),
}
# P3-E0c: session-level CAM++ merging of the M3b outputs (local CPU, no decoding)
for _thr in ("0.4", "0.3", "0.5"):
    _sfx = "" if _thr == "0.4" else f"@{_thr}"
    SYSTEMS[f"M3c{_sfx}"] = (f"m3c-thr{_thr}", M3B_RUN, f"{BLOB}/results/{M3B_RUN}/ + {MWIN}/link-m3c/{M3B_RUN}/")
    SYSTEMS[f"M2-on-M3b{_sfx}"] = (
        f"m2onm3b-thr{_thr}",
        M3B_RUN,
        f"{BLOB}/results/{M3B_RUN}/ + {MWIN}/link-m2onm3b/{M3B_RUN}/",
    )


def spk_stats(counts):
    diffs = [h - r for r, h in counts.values()]
    n = len(diffs)
    return {
        "spk_abs_err": sum(map(abs, diffs)) / n,
        "spk_signed_err": sum(diffs) / n,
        "spk_exact": sum(d == 0 for d in diffs) / n,
    }


def spk_counts_seglst(eval_dir):
    ref, hyp = defaultdict(set), defaultdict(set)
    for s in json.loads((eval_dir / "reference.normalized.seglst.json").read_text()):
        ref[s["session_id"]].add(s["speaker"])
    for s in json.loads((eval_dir / "hypothesis.normalized.seglst.json").read_text()):
        hyp[s["session_id"]].add(s["speaker"])
    return {k: (len(ref[k]), len(hyp.get(k, ()))) for k in ref}


def spk_counts_rttm(ref_rttm, hyp_rttm):
    ref, hyp = defaultdict(set), defaultdict(set)
    for path, d in ((ref_rttm, ref), (hyp_rttm, hyp)):
        for line in Path(path).read_text().splitlines():
            if line.strip():
                f = line.split()
                d[f[1]].add(f[7])
    return {k: (len(ref[k]), len(hyp.get(k, ()))) for k in ref}


def eval_metrics(eval_dir):
    scores = json.loads((eval_dir / "scores.json").read_text())
    m = {k: 100 * v["aggregate"]["error_rate"] for k, v in scores["metrics"].items()}
    der = scores["der"]["collar0.25_nooverlap"]["aggregate"]
    t = der["scored_speaker_time"]
    out = {
        "DER": 100 * (der["missed_speaker_time"] + der["falarm_speaker_time"] + der["speaker_error_time"]) / t,
        "DER_miss": 100 * der["missed_speaker_time"] / t,
        "DER_fa": 100 * der["falarm_speaker_time"] / t,
        "DER_conf": 100 * der["speaker_error_time"] / t,
        "cpWER": m["cpwer"],
        "tcpWER": m["tcpwer_collar5"],
        "ORC_WER": m["orcwer_greedy"],
        "n_sessions": len(scores["sessions"]),
    }
    out.update(spk_stats(spk_counts_seglst(eval_dir)))
    return out


def davidai_metrics(out_dir, name):
    r = json.loads((out_dir / "scores.json").read_text())[name]
    a, w = r["meeteval_der"]["collar0.25_nooverlap"], r["meeteval_wer"]
    out = {
        "DER": a["DER"],
        "DER_miss": a["miss"],
        "DER_fa": a["fa"],
        "DER_conf": a["conf"],
        "DER_c0_all": r["meeteval_der"]["collar0_all"]["DER"],
        "cpWER": w["cpwer"],
        "tcpWER": w["tcpwer_collar5"],
        "ORC_WER": w["orcwer_greedy"],
        "n_sessions": 45,
    }
    out.update(spk_stats(spk_counts_rttm(out_dir / f"{name}.ref.rttm", out_dir / f"{name}.hyp.rttm")))
    return out


rows = []
for r in csv.DictReader(open(BMC_CSV)):
    if r["dataset"] in DATASETS and (r["system"] == "M0" or (r["system"] == "M2" and r.get("variant") == "m2-thr0.4")):
        rows.append(
            {
                "system": r["system"] + "-HF",
                "dataset": r["dataset"],
                "run_id": r["run_id"],
                **{
                    k: float(r[k])
                    for k in [
                        "DER",
                        "DER_miss",
                        "DER_fa",
                        "DER_conf",
                        "cpWER",
                        "tcpWER",
                        "ORC_WER",
                        "spk_abs_err",
                        "spk_signed_err",
                        "spk_exact",
                        "RTF",
                    ]
                },
                "result_path": r["result_path"] + " (base-model-compare data/all_runs.csv)",
            }
        )
for label, (sdir, run, raw) in SYSTEMS.items():
    for ds in DATASETS:
        d = MWIN / "scores" / sdir / ds
        if not (d / "details.jsonl").exists():
            continue
        det = [json.loads(ln) for ln in open(d / "details.jsonl")]
        met = davidai_metrics(d / "davidai", sdir) if ds == "davidai-test" else eval_metrics(d / "eval")
        rows.append(
            {
                "system": label,
                "dataset": ds,
                "run_id": run,
                **met,
                "RTF": sum(r["generate_s"] for r in det) / sum(r["duration"] for r in det),
                "trunc_rate": sum(r["moss_truncated"] for r in det) / len(det),
                "result_path": f"{raw}{ds}/ ; local scores {d}",
            }
        )
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
cols = []
for r in rows:
    cols += [k for k in r if k not in cols]
with open(out / "all_runs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, cols)
    w.writeheader()
    for r in rows:
        w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
order = sys.argv[2].split(",") if len(sys.argv) > 2 else ["M0-HF", "M2-HF", "M1-vLLM", "M2-vLLM", "M3"]
lines = [
    "| 数据集 | 系统 | DER | 漏检 | 误检 | 混淆 | cpWER | ORC-WER | 说话人数误差（有符号/绝对） | Run ID |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
]
for ds in DATASETS:
    for s in order:
        for r in rows:
            if r["dataset"] == ds and r["system"] == s:
                der = " | ".join(f"{r[k]:.2f}" for k in ("DER", "DER_miss", "DER_fa", "DER_conf", "cpWER", "ORC_WER"))
                spk = f"{r['spk_signed_err']:+.2f} / {r['spk_abs_err']:.2f}"
                lines.append(f"| {NAMES[ds]} | {s} | {der} | {spk} | `{r['run_id']}` |")
(out / "main_table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
