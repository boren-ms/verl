"""Collect every number of the base-model-compare report into one CSV (one row per system x dataset x seed).

usage: python collect.py OUT.csv
"""
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

BMC = Path(os.environ.get("BMC", "/home/boren/data/bmc"))
VV = Path("/home/boren/orca/workspaces/verl/vibevoice-paper-repro/tmp/vvrepro")
PUBLIC = ["aishell4-test", "alimeeting-test", "ami-ihm", "ami-sdm", "aishell4-test-mean8", "alimeeting-test-mean8"]
V0_RUNS = {
    "seed0": "vibevoice-paper-repro-hf-fa2-b1-loopfix2-s0-20261210-r5",
    "seed1": "vibevoice-paper-repro-hf-fa2-b1-loopfix2-s1-20261210-r6",
    "seed2": "vibevoice-paper-repro-hf-fa2-b1-loopfix2-s2-20261210-r8",
}
V0_MEAN8 = "vibevoice-paper-repro-hf-fa2-b1-loopfix2-mean8-20261210-r7"
V0_DAVIDAI = {"seed0": "vibevoice-davidai-hf-fa2-b1-loopfix2-s0-20261210", "seed1": "vibevoice-davidai-hf-fa2-b1-loopfix2-s1-20261210"}
MOSS_RUNS = {"M0": "bmc-moss-m0-hf-fa2-greedy-20261210-r1", "M1": "bmc-moss-w90-hf-fa2-greedy-20261210-r1"}
BLOB = "az://orngwus2cresco/data/boren/data/verl/vibevoice_asr"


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


def spk_stats(counts):
    diffs = [h - r for r, h in counts.values()]
    n = len(diffs)
    return {"spk_abs_err": sum(map(abs, diffs)) / n, "spk_signed_err": sum(diffs) / n,
            "spk_exact": sum(d == 0 for d in diffs) / n}


def eval_metrics(eval_dir):
    scores = json.loads((eval_dir / "scores.json").read_text())
    m = {k: 100 * v["aggregate"]["error_rate"] for k, v in scores["metrics"].items()}
    der = scores["der"]["collar0.25_nooverlap"]["aggregate"]
    t = der["scored_speaker_time"]
    out = {"DER": 100 * (der["missed_speaker_time"] + der["falarm_speaker_time"] + der["speaker_error_time"]) / t,
           "DER_miss": 100 * der["missed_speaker_time"] / t, "DER_fa": 100 * der["falarm_speaker_time"] / t,
           "DER_conf": 100 * der["speaker_error_time"] / t, "cpWER": m["cpwer"], "tcpWER": m["tcpwer_collar5"],
           "ORC_WER": m["orcwer_greedy"], "n_sessions": len(scores["sessions"])}
    a0 = scores["der"]["collar0_all"]["aggregate"]
    out["DER_c0_all"] = 100 * (a0["missed_speaker_time"] + a0["falarm_speaker_time"] + a0["speaker_error_time"]) / a0["scored_speaker_time"]
    out.update(spk_stats(spk_counts_seglst(eval_dir)))
    return out


def davidai_metrics(score_json, name, out_dir):
    r = json.loads(Path(score_json).read_text())[name]
    a, z, w = r["meeteval_der"]["collar0.25_nooverlap"], r["meeteval_der"]["collar0_all"], r["meeteval_wer"]
    out = {"DER": a["DER"], "DER_miss": a["miss"], "DER_fa": a["fa"], "DER_conf": a["conf"],
           "DER_c0_all": z["DER"], "DER_c0_all_miss": z["miss"], "DER_c0_all_fa": z["fa"], "DER_c0_all_conf": z["conf"],
           "cpWER": w["cpwer"], "tcpWER": w["tcpwer_collar5"], "ORC_WER": w["orcwer_greedy"], "n_sessions": 45}
    out.update(spk_stats(spk_counts_rttm(Path(out_dir) / f"{name}.ref.rttm", Path(out_dir) / f"{name}.hyp.rttm")))
    return out


def v0_diag(details_rows, elapsed, duration):
    n = len(details_rows)
    loops = sum(any(a.get("loop") for a in (r.get("loop_recovery") or [])) for r in details_rows)
    return {"trunc_rate": sum(bool(r["truncated"]) for r in details_rows) / n, "loop_rate": loops / n,
            "RTF": elapsed / duration if duration else None}


def durations(ds):
    return {json.loads(l)["id"]: json.loads(l)["duration"] for l in open(BMC / "manifests" / f"{ds}.jsonl")}


rows = []
# ---- V0 public
for seed, run in list(V0_RUNS.items()) + [("seed0", V0_MEAN8)]:
    for ds in PUBLIC:
        if (run == V0_MEAN8) != ds.endswith("-mean8"):
            continue
        base = ds.removesuffix("-mean8")
        eval_dir = VV / "scores" / run / f"{base}-lenient"
        det = [json.loads(l) for l in open(VV / "scores" / run / f"{base}.details.jsonl")]
        el = sum(json.loads(open(p).read())["elapsed_s"] for p in glob.glob(str(VV / "results" / run / base / "gpu*" / "metrics.json")))
        dur = durations(ds)
        rows.append({"system": "V0", "dataset": ds, "seed": seed, "run_id": run, **eval_metrics(eval_dir),
                     **v0_diag(det, el, sum(dur.values())),
                     "result_path": f"{BLOB}/paper-repro/results/{run}/{base}/ ; local scores {eval_dir}"})
# ---- V0 DavidAI
for seed, run in V0_DAVIDAI.items():
    det = [json.loads(l) for p in glob.glob(str(VV / "results" / run / "davidai-test" / "gpu*" / "details.jsonl")) for l in open(p) if l.strip()]
    el = sum(json.loads(open(p).read())["elapsed_s"] for p in glob.glob(str(VV / "results" / run / "davidai-test" / "gpu*" / "metrics.json")))
    rows.append({"system": "V0", "dataset": "davidai-test", "seed": seed, "run_id": run,
                 **davidai_metrics(VV / "davidai/scores/scores.json", seed, VV / "davidai/scores"),
                 **v0_diag(det, el, sum(durations("davidai-test").values())),
                 "result_path": f"{BLOB}/paper-repro/results/{run}/ ; local scores {VV}/davidai/scores/scores.json[{seed}]"})
# ---- MOSS
systems = sorted(p.name for p in (BMC / "scores").iterdir()) if (BMC / "scores").exists() else []
for system in systems:
    label = "M0" if system == "m0" else "M1" if system == "m1" else "M2"
    run = MOSS_RUNS["M0" if label == "M0" else "M1"]
    for ds in PUBLIC + ["davidai-test"]:
        d = BMC / "scores" / system / ds
        if not (d / "details.jsonl").exists():
            continue
        det = [json.loads(l) for l in open(d / "details.jsonl")]
        diag = {"trunc_rate": sum(r["moss_truncated"] for r in det) / len(det), "loop_rate": sum(r["moss_loop"] for r in det) / len(det),
                "RTF": sum(r["generate_s"] for r in det) / sum(r["duration"] for r in det)}
        if ds == "davidai-test":
            met = davidai_metrics(d / "davidai/scores.json", system, d / "davidai")
        else:
            met = eval_metrics(d / "eval")
        rows.append({"system": label, "variant": system, "dataset": ds, "seed": "greedy", "run_id": run, **met, **diag,
                     "result_path": f"{BLOB}/base-model-compare/results/{run}/{ds}/ ; local scores {d}"})
for r in rows:
    r["delta_cp"] = r["cpWER"] - r["ORC_WER"]
cols = []
for r in rows:
    cols += [k for k in r if k not in cols]
import csv

with open(sys.argv[1], "w", newline="") as f:
    w = csv.DictWriter(f, cols)
    w.writeheader()
    for r in rows:
        w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
print(len(rows), "rows ->", sys.argv[1])
