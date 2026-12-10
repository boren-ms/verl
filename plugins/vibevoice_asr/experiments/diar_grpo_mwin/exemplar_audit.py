"""Audit M3 prefix exemplars against the reference RTTM (diagnostic only, not used by M3).

usage: python exemplar_audit.py M3_RUN_DIR DATASET[,DATASET...] --rttm DATASET=PATH ... [--json OUT]

For every exemplar of every prefixed window:
* ``ref``: reference speaker covering most of the clip; ``purity`` = its share of the clip
  (reference speech time of that speaker / clip length); clips with < 50 % reference speech
  are ``no_ref`` (e.g. silence or unannotated speech);
* ``dup``: another exemplar in the same prefix has the same ``ref`` (the history already
  split one person into two global speakers);
* each exemplar outcome is ``followed`` / ``collision_lost`` (its majority local speaker
  went to another exemplar) / ``other_miss``; collisions are split into ``same_ref`` (the
  model merged two global ids of the same person) and ``diff_ref``.
"""

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path


def load_rttm(path):
    ref = defaultdict(list)
    for line in open(path):
        f = line.split()
        if f and f[0] == "SPEAKER":
            ref[f[1]].append((float(f[3]), float(f[3]) + float(f[4]), f[7]))
    return ref


def ref_of(segs, a, b):
    cov = defaultdict(float)
    for s, e, k in segs:
        ov = min(b, e) - max(a, s)
        if ov > 0:
            cov[k] += ov
    if not cov:
        return None, 0.0
    k = max(cov, key=cov.get)
    return k, cov[k] / max(b - a, 1e-6)


def audit(rows, ref):
    c = defaultdict(int)
    for r in rows:
        segs = ref[r["id"]]
        for w in r["windows"]:
            ex = w["exemplars"]
            if not ex:
                continue
            refs = []
            for e in ex:
                k, pur = ref_of(segs, e["src_start"], e["src_end"])
                refs.append(k if pur >= 0.5 else None)
                c["exemplars"] += 1
                c["pure80"] += pur >= 0.8
                c["no_ref"] += pur < 0.5
            locs = w["exemplar_local"]
            for i, e in enumerate(ex):
                dup = refs[i] is not None and refs.count(refs[i]) > 1
                c["dup"] += dup
                if w["followed"][i]:
                    c["followed"] += 1
                    continue
                rivals = [j for j, ln in enumerate(locs) if ln is not None and ln == locs[i] and j != i]
                if rivals:
                    c["collision_lost"] += 1
                    same = refs[i] is not None and any(refs[j] == refs[i] for j in rivals)
                    c["collision_lost_same_ref" if same else "collision_lost_diff_ref"] += 1
                else:
                    c["other_miss"] += 1
            for i in range(len(ex)):
                for j in range(i + 1, len(ex)):
                    if refs[i] is not None and refs[i] == refs[j]:
                        c["dup_pairs"] += 1
            c["prefixed_windows"] += 1
            c["windows_with_dup"] += any(refs[i] is not None and refs.count(refs[i]) > 1 for i in range(len(ex)))
    n = max(c["exemplars"], 1)
    out = dict(c)
    out.update(
        {
            "pure80_pct": 100 * c["pure80"] / n,
            "no_ref_pct": 100 * c["no_ref"] / n,
            "dup_pct": 100 * c["dup"] / n,
            "followed_pct": 100 * c["followed"] / n,
            "collision_lost_same_ref_pct": 100 * c["collision_lost_same_ref"] / n,
            "collision_lost_diff_ref_pct": 100 * c["collision_lost_diff_ref"] / n,
            "other_miss_pct": 100 * c["other_miss"] / n,
        }
    )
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
        print(
            ds, json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in report[ds].items()}), flush=True
        )
    if a.json:
        a.json.write_text(json.dumps(report, indent=2))
