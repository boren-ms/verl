"""M3 speaker-memory diagnostics per dataset.

usage: python m3_stats.py M3_RUN_DIR DATASET[,DATASET...] [--json OUT]

* prefix-order adherence: share of prefix exemplars whose majority local speaker is the
  i-th distinct local speaker (first appearance) of that window's output (``followed``);
  ``literal`` = the label is literally S{i:02d}; both over all exemplars of windows >= 2;
* special cases: exemplar spans covered by several local speakers (multi), by none (empty),
  local speakers that won several exemplars (collision);
* exemplar selection: short (<3 s fallback) and skipped speakers, speakers dropped over the cap of 8;
* prefix: mean/max number of exemplars and prefix length, dropped prefix segments;
* first-window-of-session excluded (no prefix).
"""

import argparse
import glob
import json
from pathlib import Path


def load(run_dir, ds):
    rows = []
    for p in sorted(glob.glob(f"{run_dir}/{ds}/w*/details.raw.jsonl")):
        rows += [json.loads(ln) for ln in open(p) if ln.strip()]
    return rows


def stats(rows):
    c = {
        k: 0
        for k in [
            "sessions",
            "windows",
            "prefixed_windows",
            "exemplars",
            "followed",
            "literal",
            "multi",
            "empty",
            "collision",
            "short",
            "skipped",
            "dropped_over_max",
            "dropped_prefix_segments",
            "clipped_straddle",
            "windows_all_followed",
            "truncated_windows",
        ]
    }
    plen, nex = [], []
    per_session = {}
    for r in rows:
        c["sessions"] += 1
        sf = se = 0
        for w in r["windows"]:
            c["windows"] += 1
            c["truncated_windows"] += bool(w.get("truncated"))
            if not w["exemplars"]:
                continue
            c["prefixed_windows"] += 1
            k = len(w["exemplars"])
            c["exemplars"] += k
            c["followed"] += sum(w["followed"])
            c["literal"] += sum(w["literal_followed"])
            c["windows_all_followed"] += all(w["followed"])
            sf += sum(w["followed"])
            se += k
            for key in ("multi", "empty", "collision", "dropped_prefix_segments", "clipped_straddle"):
                c[key] += w["map_counts"][key]
            for key in ("short", "skipped", "dropped_over_max"):
                c[key] += w["select_stats"].get(key, 0)
            plen.append(w["prefix_len"])
            nex.append(k)
        per_session[r["id"]] = {
            "exemplars": se,
            "followed_pct": 100 * sf / se if se else None,
            "n_global_speakers": len({g for w in r["windows"] for g in w["local_to_global"].values()}),
        }
    e = max(c["exemplars"], 1)
    out = {
        **c,
        "adherence_pct": 100 * c["followed"] / e,
        "literal_adherence_pct": 100 * c["literal"] / e,
        "multi_pct": 100 * c["multi"] / e,
        "empty_pct": 100 * c["empty"] / e,
        "collision_pct": 100 * c["collision"] / e,
        "windows_all_followed_pct": 100 * c["windows_all_followed"] / max(c["prefixed_windows"], 1),
        "mean_exemplars": sum(nex) / max(len(nex), 1),
        "max_exemplars": max(nex, default=0),
        "mean_prefix_s": sum(plen) / max(len(plen), 1),
        "max_prefix_s": max(plen, default=0.0),
    }
    return out, per_session


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("datasets")
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    report = {}
    for ds in a.datasets.split(","):
        s, per = stats(load(a.run_dir, ds))
        report[ds] = {"summary": s, "sessions": per}
        print(ds, json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in s.items()}), flush=True)
    if a.json:
        a.json.write_text(json.dumps(report, indent=2))
