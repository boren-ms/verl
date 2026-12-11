"""P3-E0d: build the prefix-control plans (C silence / D foreign speech) from a saved M3b run.

usage: python build_prefix_control.py M3B_RUN_DIR MANIFEST_DIR OUT_DIR DATASET[,DATASET...]
           --rttm DATASET=PATH ... [--seed 20261210]
Writes OUT_DIR/<dataset>.json ({"sessions": {id: plan}}, see ``moss.prefix_control``) and
OUT_DIR/summary.json. Manifests give the (pod) audio path of every donor session.
"""

import argparse
import json
from pathlib import Path

from vibevoice_asr.moss.convert import read_raw
from vibevoice_asr.moss.prefix_control import build_session_plan, clean_pieces, read_rttm

SR = 16000

p = argparse.ArgumentParser()
p.add_argument("m3b_run", type=Path)
p.add_argument("manifests", type=Path)
p.add_argument("out", type=Path)
p.add_argument("datasets")
p.add_argument("--rttm", action="append", default=[])
p.add_argument("--seed", type=int, default=20261210)
a = p.parse_args()
rttm = dict(x.split("=", 1) for x in a.rttm)
a.out.mkdir(parents=True, exist_ok=True)
summary = {}
for ds in a.datasets.split(","):
    rows = read_raw(str(a.m3b_run / ds / "w*" / "details.raw.jsonl"))
    manifest = [json.loads(ln) for ln in (a.manifests / f"{ds}.jsonl").read_text().splitlines() if ln.strip()]
    audio = {r["id"]: r["audio_path"] for r in manifest}
    ref = read_rttm(rttm[ds])
    if set(ref) != set(audio) or {r["id"] for r in rows} != set(audio):
        raise SystemExit(f"{ds}: session sets differ (rttm {len(ref)}, manifest {len(audio)}, m3b {len(rows)})")
    pieces = {sid: clean_pieces(v) for sid, v in ref.items()}
    plans = {
        r["id"]: build_session_plan(
            r["id"], r["windows"], dataset=ds, sessions=sorted(audio), pieces=pieces, audio=audio, sr=SR, seed=a.seed
        )
        for r in rows
    }
    for r in rows:  # input length check against the M3b run (prefix + window)
        for w, lay in zip(sorted(r["windows"], key=lambda w: w["index"]), plans[r["id"]]["windows"], strict=True):
            if abs(lay["prefix_samples"] / SR + w["length"] - w["input_s"]) > 0.002:
                raise SystemExit(f"{ds}/{r['id']}/{w['index']}: input {w['input_s']} != layout")
    (a.out / f"{ds}.json").write_text(
        json.dumps({"dataset": ds, "seed": a.seed, "source": str(a.m3b_run), "sessions": plans}, indent=1)
    )
    nwin = sum(len(pl["windows"]) for pl in plans.values())
    npre = sum(1 for pl in plans.values() for w in pl["windows"] if w["prefix_samples"])
    nslot = sum(len(w["slots"]) for pl in plans.values() for w in pl["windows"])
    summary[ds] = {
        "sessions": len(plans),
        "windows": nwin,
        "windows_with_prefix": npre,
        "slots": nslot,
        "prefix_s_total": round(sum(w["prefix_samples"] for pl in plans.values() for w in pl["windows"]) / SR, 2),
        "donor_speakers_used": sum(len(pl["assign"]) for pl in plans.values()),
        "donor_speakers_skipped_short": sum(len(pl["skipped_donor_speakers"]) for pl in plans.values()),
        "same_session_donor": sum(1 for pl in plans.values() for d, _ in pl["assign"].values() if d == pl["session"]),
    }
    print(ds, summary[ds], flush=True)
(a.out / "summary.json").write_text(json.dumps(summary, indent=1))
