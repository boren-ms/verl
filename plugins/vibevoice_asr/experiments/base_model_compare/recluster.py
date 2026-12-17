"""Sensitivity only: re-cluster stored CAM++ embeddings at extra thresholds (same code path as speaker_link).

usage: python recluster.py LINK_DIR THR[,THR...]
"""
import json
import sys
from pathlib import Path

import numpy as np

from vibevoice_asr.moss.speaker_link import constrained_ahc

d = Path(sys.argv[1])
store = np.load(d / "embeddings.npz")
meta = json.loads((d / "embeddings.meta.json").read_text())
for thr in [float(t) for t in sys.argv[2].split(",")]:
    maps = {}
    for sid, m in meta.items():
        e = store[sid]
        if not len(e):
            maps[sid] = {}
            continue
        valid = ~np.isnan(e).any(axis=1)
        sim = np.where(np.outer(valid, valid), np.nan_to_num(e) @ np.nan_to_num(e).T, -1.0)
        lab = constrained_ahc(sim, m["groups"], thr)
        maps[sid] = {label: f"spk{c:02d}" for label, c in zip(m["labels"], lab)}
    (d / f"speaker_map.thr{thr:g}.json").write_text(json.dumps(maps, indent=1))
    print(d.name, thr, round(float(np.mean([len(set(v.values())) for v in maps.values()])), 2))
