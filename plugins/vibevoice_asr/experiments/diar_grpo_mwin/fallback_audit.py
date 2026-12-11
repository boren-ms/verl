"""M3b CAM++ fallback statistics, checked against the reference RTTM (diagnostic only).

usage: python fallback_audit.py RUN_DIR DATASET[,DATASET...] --rttm DATASET=PATH ... [--json OUT]

For every fallback record (a local speaker the prefix did not map, windows >= 2):
* ``merged`` (joined an existing global speaker) or ``new`` (by reason: ``short`` < 1 s of
  non-overlapping speech, ``below_threshold``, ``all_occupied``, ``no_candidates``);
* reference identity of the local speaker = reference speaker with the most overlap with its
  output segments in this window; reference identity of a global speaker = the same over all
  its output segments in earlier windows;
* a merge is correct when both identities agree; a new id is ``new_should_merge`` when the
  local speaker's identity already belongs to some existing global speaker, otherwise
  ``new_correct``; records whose local speaker has no reference overlap are ``no_ref``.
"""

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

from exemplar_audit import load_rttm

from vibevoice_asr.moss.memory import Exemplar, map_window


def identity(ref_segs, intervals):
    cov = defaultdict(float)
    for a, b in intervals:
        for s, e, k in ref_segs:
            ov = min(b, e) - max(a, s)
            if ov > 0:
                cov[k] += ov
    return max(cov, key=cov.get) if cov else None


def audit(rows, ref):
    c = defaultdict(int)
    for r in rows:
        ref_segs = ref[r["id"]]
        prior = defaultdict(list)
        next_global = 1
        for w in sorted(r["windows"], key=lambda w: w["index"]):
            stored = w.get("fallback") or []
            m = map_window(
                w["raw"],
                exemplars=[Exemplar(**e) for e in w["exemplars"]],
                prefix_len=w["prefix_len"],
                window_offset=w["offset"],
                next_global=next_global,
                resolve=(lambda u, s, o, stored=stored: stored) if stored else None,
            )
            assert m.local_to_global == w["local_to_global"], (r["id"], w["index"])
            lo, hi = w["offset"], w["offset"] + w["length"]
            gid = {g: identity(ref_segs, iv) for g, iv in prior.items()}
            for rec in stored:
                c["triggered"] += 1
                c[f"reason_{rec['reason']}"] += 1
                c["prefixed_window" if w["exemplars"] else "no_prefix_window"] += 1
                g = m.local_to_global[rec["local"]]
                own = [(max(lo, s.start), min(hi, s.end)) for s in m.segments if s.speaker == g]
                lid = identity(ref_segs, [(a, b) for a, b in own if b > a])
                if rec["assigned"] is not None:
                    c["merged"] += 1
                    if lid is None:
                        c["merged_no_ref"] += 1
                    elif gid.get(g) == lid:
                        c["merged_correct"] += 1
                    else:
                        c["merged_wrong"] += 1
                else:
                    c["new"] += 1
                    if lid is None:
                        c["new_no_ref"] += 1
                    elif lid in gid.values():
                        c["new_should_merge"] += 1
                    else:
                        c["new_correct"] += 1
            for s in m.segments:
                a, b = max(lo, s.start), min(hi, s.end)
                if b > a:
                    prior[s.speaker].append((a, b))
            next_global = m.next_global
    out = dict(c)
    n = max(c["triggered"], 1)
    out["merged_pct"] = 100 * c["merged"] / n
    out["new_pct"] = 100 * c["new"] / n
    out["merge_acc_pct"] = 100 * c["merged_correct"] / max(c["merged_correct"] + c["merged_wrong"], 1)
    out["new_correct_pct"] = 100 * c["new_correct"] / max(c["new_correct"] + c["new_should_merge"], 1)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("datasets")
    p.add_argument("--rttm", action="append", default=[])
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    rttms = dict(x.split("=", 1) for x in a.rttm)
    report = {}
    for ds in a.datasets.split(","):
        rows = [
            json.loads(ln)
            for f in sorted(glob.glob(f"{a.run_dir}/{ds}/w*/details.raw.jsonl"))
            for ln in open(f)
            if ln.strip()
        ]
        report[ds] = audit(rows, load_rttm(rttms[ds]))
        print(ds, json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in sorted(report[ds].items())}))
    if a.json:
        a.json.write_text(json.dumps(report, indent=2))
