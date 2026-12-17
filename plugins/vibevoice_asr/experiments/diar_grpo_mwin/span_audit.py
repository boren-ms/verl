"""How often does one output segment span several prefix clips (across the 0.5 s silence)?

usage: python span_audit.py M3_RUN_DIR DATASET[,DATASET...] [--json OUT]
For each prefixed window: number of output segments that overlap >= 2 exemplar clips; for each
exemplar that lost a collision: whether its rival is an adjacent clip and whether a single output
segment covers both.
"""

import argparse
import glob
import json
from pathlib import Path

from vibevoice_asr.moss.format import parse_moss


def ov(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


p = argparse.ArgumentParser()
p.add_argument("run_dir")
p.add_argument("datasets")
p.add_argument("--json", type=Path)
a = p.parse_args()
report = {}
for ds in a.datasets.split(","):
    c = dict.fromkeys(
        ["windows", "spanning_segments", "windows_with_spanning", "collision_lost", "rival_adjacent", "same_segment"], 0
    )
    for f in sorted(glob.glob(f"{a.run_dir}/{ds}/w*/details.raw.jsonl")):
        for line in open(f):
            r = json.loads(line)
            for w in r["windows"]:
                ex = w["exemplars"]
                if not ex:
                    continue
                c["windows"] += 1
                segs = [s for s in parse_moss(w["raw"]) if s.start < w["prefix_len"]]
                span = [s for s in segs if sum(ov(s.start, s.end, e["pos_start"], e["pos_end"]) > 0.2 for e in ex) >= 2]
                c["spanning_segments"] += len(span)
                c["windows_with_spanning"] += bool(span)
                locs = w["exemplar_local"]
                for i, e in enumerate(ex):
                    if w["followed"][i] or locs[i] is None:
                        continue
                    rivals = [j for j, x in enumerate(locs) if x == locs[i] and j != i]
                    if not rivals:
                        continue
                    c["collision_lost"] += 1
                    c["rival_adjacent"] += any(abs(j - i) == 1 for j in rivals)
                    c["same_segment"] += any(
                        ov(s.start, s.end, e["pos_start"], e["pos_end"]) > 0.2
                        and ov(s.start, s.end, ex[j]["pos_start"], ex[j]["pos_end"]) > 0.2
                        for s in segs
                        for j in rivals
                    )
    c["windows_with_spanning_pct"] = 100 * c["windows_with_spanning"] / max(c["windows"], 1)
    c["rival_adjacent_pct"] = 100 * c["rival_adjacent"] / max(c["collision_lost"], 1)
    c["same_segment_pct"] = 100 * c["same_segment"] / max(c["collision_lost"], 1)
    report[ds] = c
    print(ds, json.dumps({k: round(v, 1) if isinstance(v, float) else v for k, v in c.items()}), flush=True)
if a.json:
    a.json.write_text(json.dumps(report, indent=2))
