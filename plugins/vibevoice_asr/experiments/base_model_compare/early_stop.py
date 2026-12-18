"""Early-stop diagnostic: share of sessions whose last hypothesis segment ends > 120 s before the audio end.

usage: python early_stop.py OUT.csv
"""
import csv
import json
import sys
from pathlib import Path

from vibevoice_asr import meeting_eval as me

me.LENIENT = True
BMC = Path("/home/boren/data/bmc")
VV = Path("/home/boren/orca/workspaces/verl/vibevoice-paper-repro/tmp/vvrepro")
GAP = 120.0
DS = ["aishell4-test", "alimeeting-test", "ami-ihm", "ami-sdm", "aishell4-test-mean8", "alimeeting-test-mean8", "davidai-test"]
V0 = {"seed0": "vibevoice-paper-repro-hf-fa2-b1-loopfix2-s0-20261210-r5", "seed1": "vibevoice-paper-repro-hf-fa2-b1-loopfix2-s1-20261210-r6",
      "seed2": "vibevoice-paper-repro-hf-fa2-b1-loopfix2-s2-20261210-r8"}


def dur(ds):
    return {json.loads(l)["id"]: json.loads(l)["duration"] for l in open(BMC / "manifests" / f"{ds}.jsonl")}


def rate(details, durations):
    ids = []
    for r in details:
        segs, _ = me.parse_row(r)
        end = max((s["end_s"] for s in segs), default=0.0)
        if end < durations[r["id"]] - GAP:
            ids.append(f"{r['id']}@{end:.0f}/{durations[r['id']]:.0f}")
    return len(ids) / len(details), ids


rows = []
for ds in DS:
    d = dur(ds)
    for s in ["m0", "m1", "m2-thr0.4"]:
        p = BMC / "scores" / s / ds / "details.jsonl"
        if p.exists():
            r, ids = rate([json.loads(l) for l in open(p)], d)
            rows.append({"system": s, "dataset": ds, "run": "greedy", "early_stop_rate": round(r, 4), "sessions": " ".join(ids)})
    if ds == "davidai-test":
        continue
    runs = V0.items() if not ds.endswith("mean8") else [("seed0", "vibevoice-paper-repro-hf-fa2-b1-loopfix2-mean8-20261210-r7")]
    for seed, run in runs:
        det = [json.loads(l) for l in open(VV / "scores" / run / f"{ds.removesuffix('-mean8')}.details.jsonl")]
        r, ids = rate(det, d)
        rows.append({"system": "V0", "dataset": ds, "run": seed, "early_stop_rate": round(r, 4), "sessions": " ".join(ids)})
with open(sys.argv[1], "w", newline="") as f:
    w = csv.DictWriter(f, list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print(r["system"], r["dataset"], r["run"], r["early_stop_rate"], r["sessions"][:160])
