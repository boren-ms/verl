"""P3-E0d analysis: main table, noise band, per-session paired differences, decision rules, position buckets.

usage (scoring venv, needs meeteval for the DavidAI per-session DER):
  python e0d_analyze.py OUT_DIR
Reads $MWIN/scores/<system>/<dataset>/ written by ../base_model_compare/score.py and the raw runs
under $MWIN/results/. Writes OUT_DIR/{all_runs.csv, main_table.md, e0d_analysis.json, e0d_tables.md}.
All rules were fixed in the task before any number was seen (see the P3-E0d report).
"""

import csv
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

MWIN = Path(os.environ.get("MWIN", "/home/boren/data/mwin"))
VV = Path("/home/boren/orca/workspaces/verl/vibevoice-paper-repro/tmp/vvrepro/prepared")
BMC_CSV = Path(
    "/home/boren/code/asr-exp-results/reports/2026-12/base-model-compare-20261210/moss_vs_vibevoice_same_protocol/data/all_runs.csv"
)
BLOB = "az://orngwus2cresco/data/boren/data/verl/vibevoice_asr/diar-grpo-mwin"
DATASETS = ["davidai-test", "aishell4-test", "alimeeting-test", "ami-ihm", "ami-sdm"]
PUBLIC = DATASETS[1:]
NAMES = {
    "davidai-test": "DavidAI",
    "aishell4-test": "AISHELL-4",
    "alimeeting-test": "AliMeeting Test",
    "ami-ihm": "AMI-IHM",
    "ami-sdm": "AMI-SDM",
}
R = {
    "m1r1": "mwin-moss-m1-vllm-20261210-r1",
    "m1r2": "mwin-moss-m1-vllm-20261210-r2",
    "m3br1": "mwin-moss-m3b-vllm-20261210-r1",
    "m3br2": "mwin-moss-m3b-vllm-20261210-r2",
    "c": "mwin-moss-m3bsil-vllm-20261210-r1",
    "d": "mwin-moss-m3bfor-vllm-20261210-r1",
}
E = f"{BLOB}/e0d/link-m2"
SYSTEMS = {  # label: (score dir, run id, result path)  -- all M2 maps recomputed on the pod GPU in P3-E0d
    "M2-vLLM r1": ("e0d-m2vllm-r1-thr0.4", R["m1r1"], f"{BLOB}/results/{R['m1r1']}/ + {E}/{R['m1r1']}/"),
    "M2-vLLM r2": ("e0d-m2vllm-r2-thr0.4", R["m1r2"], f"{BLOB}/results/{R['m1r2']}/ + {E}/{R['m1r2']}/"),
    "M2-on-M3b r1": ("e0d-m2onm3b-r1-thr0.4", R["m3br1"], f"{BLOB}/results/{R['m3br1']}/ + {E}/{R['m3br1']}/"),
    "M2-on-M3b r2": ("e0d-m2onm3b-r2-thr0.4", R["m3br2"], f"{BLOB}/results/{R['m3br2']}/ + {E}/{R['m3br2']}/"),
    "C+M2": ("e0d-c-m2-thr0.4", R["c"], f"{BLOB}/results/{R['c']}/ + {E}/{R['c']}/"),
    "D+M2": ("e0d-d-m2-thr0.4", R["d"], f"{BLOB}/results/{R['d']}/ + {E}/{R['d']}/"),
}
CHECKS = {  # earlier numbers of the same runs (other CAM++ device) for the consistency check
    "M2-vLLM r1 (P3-E0, pod GPU)": ("m2-vllm-thr0.4", R["m1r1"], f"{BLOB}/link/{R['m1r1']}/"),
    "M2-on-M3b r1 (P3-E0c, local CPU)": ("m2onm3b-thr0.4", R["m3br1"], f"{MWIN}/link-m2onm3b/{R['m3br1']}/"),
}
METRICS = ["DER", "DER_miss", "DER_fa", "DER_conf", "cpWER", "ORC_WER", "spk_signed_err", "spk_abs_err"]


# ---------------- metrics (same definitions as collect.py) ----------------


def spk_stats(counts):
    diffs = [h - r for r, h in counts.values()]
    n = len(diffs)
    return {"spk_abs_err": sum(map(abs, diffs)) / n, "spk_signed_err": sum(diffs) / n}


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


def public_metrics(eval_dir):
    scores = json.loads((eval_dir / "scores.json").read_text())
    m = {k: 100 * v["aggregate"]["error_rate"] for k, v in scores["metrics"].items()}
    der = scores["der"]["collar0.25_nooverlap"]
    a = der["aggregate"]
    t = a["scored_speaker_time"]
    out = {
        "DER": 100 * (a["missed_speaker_time"] + a["falarm_speaker_time"] + a["speaker_error_time"]) / t,
        "DER_miss": 100 * a["missed_speaker_time"] / t,
        "DER_fa": 100 * a["falarm_speaker_time"] / t,
        "DER_conf": 100 * a["speaker_error_time"] / t,
        "cpWER": m["cpwer"],
        "ORC_WER": m["orcwer_greedy"],
        "n_sessions": len(scores["sessions"]),
    }
    out.update(spk_stats(spk_counts_seglst(eval_dir)))
    per = {
        sid: {
            "DER": 100
            * (v["missed_speaker_time"] + v["falarm_speaker_time"] + v["speaker_error_time"])
            / v["scored_speaker_time"],
            "DER_miss": 100 * v["missed_speaker_time"] / v["scored_speaker_time"],
        }
        for sid, v in der["per_session"].items()
    }
    return out, per


def davidai_metrics(out_dir, name):
    import meeteval

    r = json.loads((out_dir / "scores.json").read_text())[name]
    a, w = r["meeteval_der"]["collar0.25_nooverlap"], r["meeteval_wer"]
    out = {
        "DER": a["DER"],
        "DER_miss": a["miss"],
        "DER_fa": a["fa"],
        "DER_conf": a["conf"],
        "cpWER": w["cpwer"],
        "ORC_WER": w["orcwer_greedy"],
        "n_sessions": 45,
    }
    out.update(spk_stats(spk_counts_rttm(out_dir / f"{name}.ref.rttm", out_dir / f"{name}.hyp.rttm")))
    ref = meeteval.io.RTTM.load(out_dir / f"{name}.ref.rttm")
    hyp = meeteval.io.RTTM.load(out_dir / f"{name}.hyp.rttm")
    uem = meeteval.io.UEM.load(out_dir / f"{name}.ref.uem")
    res = meeteval.der.md_eval_22(ref, hyp, collar=0.25, regions="nooverlap", uem=uem)
    per = {}
    for sid, v in res.items():
        t = float(v.scored_speaker_time)
        per[sid] = {
            "DER": 100 * float(v.missed_speaker_time + v.falarm_speaker_time + v.speaker_error_time) / t,
            "DER_miss": 100 * float(v.missed_speaker_time) / t,
        }
    return out, per


def load_system(score_dir, ds):
    out = MWIN / "scores" / score_dir / ds
    if ds == "davidai-test":
        return davidai_metrics(out / "davidai", score_dir)
    return public_metrics(out / "eval")


# ---------------- raw-output identity (r1 vs r2) ----------------


def raw_windows(run, ds):
    rows = {}
    for p in sorted(glob.glob(str(MWIN / "results" / run / ds / "w*" / "details.raw.jsonl"))):
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = [w["raw"] for w in sorted(r["windows"], key=lambda w: w["index"])]
    return rows


def identity(run_a, run_b, ds):
    a, b = raw_windows(run_a, ds), raw_windows(run_b, ds)
    assert set(a) == set(b), (run_a, run_b, ds)
    nw = sum(len(v) for v in a.values())
    same_w = sum(x == y for k in a for x, y in zip(a[k], b[k], strict=True))
    first = [next((i for i, (x, y) in enumerate(zip(a[k], b[k], strict=True)) if x != y), None) for k in a]
    return {
        "sessions": len(a),
        "sessions_identical": sum(a[k] == b[k] for k in a),
        "windows": nw,
        "windows_identical": same_w,
        "window0_identical": sum(a[k][0] == b[k][0] for k in a),
        "median_first_diff_window": float(np.median([f for f in first if f is not None]))
        if any(f is not None for f in first)
        else None,
    }


def shard_overlap(run_a, run_b, ds):
    """Share of sessions whose shard-mates (the sessions batched with them) differ between two runs."""

    def mates(run):
        out = {}
        for p in glob.glob(str(MWIN / "results" / run / ds / "w*" / "manifest.jsonl")):
            ids = [json.loads(x)["id"] for x in open(p) if x.strip()]
            for i in ids:
                out[i] = frozenset(ids)
        return out

    a, b = mates(run_a), mates(run_b)
    return {"sessions": len(a), "same_shard_mates": sum(a[k] == b.get(k) for k in a)}


# ---------------- frame-level miss by position in the window (diagnostic) ----------------

FR = 100  # frames per second
BUCKETS = [(0, 10), (10, 80), (80, 90)]


def ref_frames(ds):
    """{session: (single-speaker mask outside 0.25 s collars, scored mask)} at 10 ms."""
    if ds == "davidai-test":
        rttm = MWIN / "scores" / "m2-vllm-thr0.4" / ds / "davidai" / "m2-vllm-thr0.4.ref.rttm"
        uem = rttm.with_name("m2-vllm-thr0.4.ref.uem")
    else:
        rttm, uem = VV / ds / "reference.rttm", VV / ds / "reference.uem"
    segs = defaultdict(list)
    for line in open(rttm):
        f = line.split()
        if f and f[0] == "SPEAKER":
            segs[f[1]].append((float(f[3]), float(f[3]) + float(f[4])))
    bounds = {}
    for line in open(uem):
        f = line.split()
        if f:
            bounds[f[0]] = (float(f[2]), float(f[3]))
    out = {}
    for sid, ss in segs.items():
        lo, hi = bounds[sid]
        n = int(np.ceil(hi * FR)) + 1
        cnt = np.zeros(n, np.int16)
        collar = np.zeros(n, bool)
        for a, b in ss:
            cnt[int(round(a * FR)) : int(round(b * FR))] += 1
            for t in (a, b):
                collar[max(0, int(round((t - 0.25) * FR))) : int(round((t + 0.25) * FR))] = True
        scored = np.zeros(n, bool)
        scored[int(round(lo * FR)) : int(round(hi * FR))] = True
        out[sid] = (cnt == 1) & ~collar & scored
    return out


def hyp_frames(score_dir, ds, ref):
    out = {}
    for line in open(MWIN / "scores" / score_dir / ds / "details.jsonl"):
        r = json.loads(line)
        n = len(ref[r["id"]])
        m = np.zeros(n, bool)
        for s in json.loads(r["raw_response"]):
            a, b = float(s["Start"]), float(s["End"])
            m[max(0, int(round(a * FR))) : min(n, int(round(b * FR)))] = True
        out[r["id"]] = m
    return out


def position_buckets(score_dir, ds, ref):
    hyp = hyp_frames(score_dir, ds, ref)
    res = {f"{a}-{b}": [0, 0] for a, b in BUCKETS}
    for sid, r in ref.items():
        pos = (np.arange(len(r)) / FR) % 90.0
        miss = r & ~hyp[sid]
        for a, b in BUCKETS:
            sel = r & (pos >= a) & (pos < b)
            res[f"{a}-{b}"][0] += int(miss[sel].sum())
            res[f"{a}-{b}"][1] += int(sel.sum())
    return {k: {"miss_s": m / FR, "ref_s": t / FR, "miss_pct": 100 * m / max(t, 1)} for k, (m, t) in res.items()}


# ---------------- main ----------------


def main():
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    agg, per = {}, {}
    for label, (sd, _, _) in {**SYSTEMS, **CHECKS}.items():
        for ds in DATASETS:
            agg[label, ds], per[label, ds] = load_system(sd, ds)
    m0 = {}
    for r in csv.DictReader(open(BMC_CSV)):
        if r["dataset"] in DATASETS and r["system"] == "M0":
            m0[r["dataset"]] = r
    for ds in DATASETS:
        r = m0[ds]
        agg["M0-HF", ds] = {
            "DER": float(r["DER"]),
            "DER_miss": float(r["DER_miss"]),
            "DER_fa": float(r["DER_fa"]),
            "DER_conf": float(r["DER_conf"]),
            "cpWER": float(r["cpWER"]),
            "ORC_WER": float(r["ORC_WER"]),
            "spk_signed_err": float(r["spk_signed_err"]),
            "spk_abs_err": float(r["spk_abs_err"]),
        }
    labels = [*SYSTEMS, "M0-HF"]
    srcs = {**SYSTEMS, **CHECKS, "M0-HF": ("bmc", m0[DATASETS[0]].get("run_id", ""), str(BMC_CSV))}

    # noise band, means, paired differences, rules
    analysis = {"noise_band": {}, "means": {}, "paired": {}, "rules": {}, "identity": {}, "shards": {}, "position": {}}
    for ds in DATASETS:
        band = {}
        for k in METRICS:
            d_a = abs(agg["M2-vLLM r1", ds][k] - agg["M2-vLLM r2", ds][k])
            d_b = abs(agg["M2-on-M3b r1", ds][k] - agg["M2-on-M3b r2", ds][k])
            band[k] = {"M2-vLLM": d_a, "M2-on-M3b": d_b, "band": max(d_a, d_b)}
        analysis["noise_band"][ds] = band
        mean = {
            "A": {k: (agg["M2-vLLM r1", ds][k] + agg["M2-vLLM r2", ds][k]) / 2 for k in METRICS},
            "B": {k: (agg["M2-on-M3b r1", ds][k] + agg["M2-on-M3b r2", ds][k]) / 2 for k in METRICS},
            "C": {k: agg["C+M2", ds][k] for k in METRICS},
            "D": {k: agg["D+M2", ds][k] for k in METRICS},
        }
        analysis["means"][ds] = mean
        sess = sorted(per["M2-vLLM r1", ds])
        pd = {}
        for k in ("DER_miss", "DER"):
            diffs = [
                (per["M2-on-M3b r1", ds][s][k] + per["M2-on-M3b r2", ds][s][k]) / 2
                - (per["M2-vLLM r1", ds][s][k] + per["M2-vLLM r2", ds][s][k]) / 2
                for s in sess
            ]
            pd[k] = {
                "sessions": len(diffs),
                "lower": sum(d < 0 for d in diffs),
                "higher": sum(d > 0 for d in diffs),
                "equal": sum(d == 0 for d in diffs),
                "median_diff": float(np.median(diffs)),
                "per_session": dict(zip(sess, [round(d, 3) for d in diffs], strict=True)),
            }
        analysis["paired"][ds] = pd
        bm = band["DER_miss"]["band"]
        a_m, b_m, c_m, d_m = (mean[x]["DER_miss"] for x in "ABCD")
        r1_miss = (b_m < a_m) and (a_m - b_m > bm)
        r1_der = mean["B"]["DER"] < mean["A"]["DER"]
        r2 = (c_m - b_m > bm) and (d_m - b_m > bm)
        r3 = abs(c_m - b_m) <= bm
        r4 = abs(d_m - b_m) <= bm and (c_m - b_m > bm)
        analysis["rules"][ds] = {
            "band_miss": bm,
            "A_miss": a_m,
            "B_miss": b_m,
            "C_miss": c_m,
            "D_miss": d_m,
            "rule1_miss_lower_beyond_band": r1_miss,
            "rule1_der_lower": r1_der,
            "rule2_exemplars": r2,
            "rule3_length_position_only": r3,
            "rule4_any_speech": r4,
        }
        analysis["identity"][ds] = {
            "M1 r1 vs r2": identity(R["m1r1"], R["m1r2"], ds),
            "M3b r1 vs r2": identity(R["m3br1"], R["m3br2"], ds),
            "M3b r1 vs C (window 0 has no prefix in both)": identity(R["m3br1"], R["c"], ds),
            "C vs D": identity(R["c"], R["d"], ds),
        }
        analysis["shards"][ds] = {
            "M1 r1 vs r2": shard_overlap(R["m1r1"], R["m1r2"], ds),
            "M3b r1 vs r2": shard_overlap(R["m3br1"], R["m3br2"], ds),
        }
        ref = ref_frames(ds)
        analysis["position"][ds] = {lab: position_buckets(SYSTEMS[lab][0], ds, ref) for lab in SYSTEMS}
    n1 = sum(analysis["rules"][d]["rule1_miss_lower_beyond_band"] for d in PUBLIC)
    n1d = sum(analysis["rules"][d]["rule1_der_lower"] for d in PUBLIC)
    analysis["rule1_overall"] = {"miss_sets": n1, "der_sets": n1d, "holds": n1 >= 3 and n1d >= 3}

    # CSV + markdown
    with open(out_dir / "all_runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "dataset", *METRICS, "run_id", "score_dir", "result_path"])
        for lab in [*labels, *CHECKS]:
            for ds in DATASETS:
                m = agg[lab, ds]
                sd, rid, path = srcs[lab]
                if lab == "M0-HF":
                    sd, rid, path = "-", m0[ds].get("run_id", ""), m0[ds].get("result_path", str(BMC_CSV))
                w.writerow([lab, ds, *[f"{m[k]:.3f}" for k in METRICS], rid, f"{MWIN}/scores/{sd}/{ds}/", path])
    md = [
        "| 数据集 | 系统 | DER | 漏检 | 误检 | 混淆 | cpWER | ORC-WER | 说话人数误差（有符号/绝对） | Run ID |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for ds in DATASETS:
        for lab in labels:
            m = agg[lab, ds]
            rid = srcs[lab][1] if lab != "M0-HF" else m0[ds].get("run_id", "")
            md.append(
                f"| {NAMES[ds]} | {lab} | {m['DER']:.2f} | {m['DER_miss']:.2f} | {m['DER_fa']:.2f} | "
                f"{m['DER_conf']:.2f} | {m['cpWER']:.2f} | {m['ORC_WER']:.2f} | "
                f"{m['spk_signed_err']:+.2f} / {m['spk_abs_err']:.2f} | `{rid}` |"
            )
    (out_dir / "main_table.md").write_text("\n".join(md) + "\n")
    checks = ["| 数据集 | 系统 | 指标 | P3-E0d（pod GPU） | 原数字 | 差 |", "|---|---|---|---:|---:|---:|"]
    for ds in DATASETS:
        for new, old in (
            ("M2-vLLM r1", "M2-vLLM r1 (P3-E0, pod GPU)"),
            ("M2-on-M3b r1", "M2-on-M3b r1 (P3-E0c, local CPU)"),
        ):
            for k in ("DER", "DER_conf", "cpWER"):
                a, b = agg[new, ds][k], agg[old, ds][k]
                checks.append(f"| {NAMES[ds]} | {new} | {k} | {a:.2f} | {b:.2f} | {a - b:+.2f} |")
    (out_dir / "consistency_check.md").write_text("\n".join(checks) + "\n")
    analysis["aggregate"] = {f"{lab}|{ds}": agg[lab, ds] for lab, ds in agg}
    (out_dir / "e0d_analysis.json").write_text(json.dumps(analysis, indent=1, ensure_ascii=False))
    print(json.dumps({"rules": analysis["rules"], "rule1_overall": analysis["rule1_overall"]}, indent=1))


if __name__ == "__main__":
    main()
