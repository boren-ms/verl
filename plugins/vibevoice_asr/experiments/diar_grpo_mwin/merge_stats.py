"""M3c merge statistics against the reference (diagnostic only, not used by M3c).

usage: python merge_stats.py M3B_SCORES LINK_M3C_ROOT DATASETS THRESHOLDS --rttm DATASET=PATH ... [--json OUT]

M3B_SCORES is the scored M3b dir (``.../scores/m3b-vllm``; ``<dataset>/details.jsonl`` holds the
M3b global labels). LINK_M3C_ROOT holds ``<dataset>/merges.thr{t}.json`` from ``moss.session_merge``.

* each M3b global id gets an overlap vector over reference speakers (seconds of its segments
  overlapping each reference speaker); its reference identity is the argmax (``None`` without
  any overlap);
* a merge step (cluster A + cluster B in AHC order) is ``correct`` when the summed overlap
  vectors of A and B have the same argmax, ``wrong`` otherwise, ``undetermined`` when either
  side has no reference overlap;
* ``pairs`` counts merge steps (a cluster of k ids = k - 1 steps); ``no_embedding`` counts ids
  left untouched because none of their (window, id) units had >= 1 s of clean speech.
* ``same_ref_pairs`` (threshold independent): every pair of M3b ids of one session with the same
  reference identity, i.e. a split that a perfect merge would undo, classified by the first
  reason it cannot be merged directly: ``no_embedding`` (either id), ``cannot_link`` (the two
  ids occur in one window), else by cosine of their mean embeddings (``sim_ge_0.4`` /
  ``sim_lt_0.4``). ``same_ref_seconds`` weights each pair by the smaller id's reference-overlap
  time. For ``cannot_link`` pairs, ``cannot_link_shared`` gives the number of shared windows and the
  smaller id's clean speech (``units.json`` seconds) summed over those windows (medians, and the
  share of pairs where that is < 1 s, i.e. one id only leaks briefly into the other's window).
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from exemplar_audit import load_rttm
from vibevoice_asr.moss.session_merge import global_embeddings


def overlap_vectors(hyp, ref):
    names = sorted({k for _, _, k in ref})
    idx = {k: i for i, k in enumerate(names)}
    vec = defaultdict(lambda: np.zeros(max(len(names), 1)))
    for a, b, g in hyp:
        v = vec[g]
        for s, e, k in ref:
            ov = min(b, e) - max(a, s)
            if ov > 0:
                v[idx[k]] += ov
    return vec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("m3b_scores", type=Path)
    p.add_argument("link_root", type=Path)
    p.add_argument("datasets")
    p.add_argument("thresholds")
    p.add_argument("--rttm", action="append", default=[])
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    rttms = dict(x.split("=", 1) for x in a.rttm)
    report = defaultdict(dict)
    for ds in a.datasets.split(","):
        ref = load_rttm(rttms[ds])
        hyp = {}
        for line in open(a.m3b_scores / ds / "details.jsonl"):
            d = json.loads(line)
            hyp[d["id"]] = [(s["Start"], s["End"], s["Speaker"]) for s in json.loads(d["raw_response"])]
        units = json.loads((a.link_root / ds / "units.json").read_text())
        store = np.load(a.link_root / ds / "embeddings.npz")
        pairs, secs = defaultdict(int), defaultdict(float)
        shared_n, shared_s = [], []
        for sid, meta in units.items():
            vec = overlap_vectors(hyp[sid], ref[sid])
            embs = [None if np.isnan(e).any() else e for e in store[sid]]
            gemb = global_embeddings(meta["units"], embs)
            occurs = {g: set(v) for g, v in meta["occurs"].items()}
            ids = sorted(g for g in occurs if vec[g].any())
            for i, g in enumerate(ids):
                for h in ids[i + 1 :]:
                    if int(np.argmax(vec[g])) != int(np.argmax(vec[h])):
                        continue
                    if g not in gemb or h not in gemb:
                        why = "no_embedding"
                    elif occurs[g] & occurs[h]:
                        why = "cannot_link"
                        both = occurs[g] & occurs[h]
                        per = defaultdict(float)
                        for u in meta["units"]:
                            if u["window"] in both and u["global"] in (g, h):
                                per[u["global"]] += u["seconds"]
                        shared_n.append(len(both))
                        shared_s.append(min(per[g], per[h]))
                    else:
                        why = "sim_ge_0.4" if float(gemb[g] @ gemb[h]) >= 0.4 else "sim_lt_0.4"
                    pairs[why] += 1
                    secs[why] += float(min(vec[g].sum(), vec[h].sum()))
        report[ds]["same_ref_pairs"] = dict(pairs)
        report[ds]["same_ref_seconds"] = {k: round(v, 1) for k, v in secs.items()}
        report[ds]["cannot_link_shared"] = {
            "pairs": len(shared_n),
            "median_windows": float(np.median(shared_n)) if shared_n else None,
            "median_min_clean_s": float(np.median(shared_s)) if shared_s else None,
            "frac_min_clean_lt_1s": float(np.mean(np.array(shared_s) < 1.0)) if shared_s else None,
        }
        print(ds, "same-ref pairs", dict(pairs), report[ds]["cannot_link_shared"], flush=True)
        for thr in a.thresholds.split(","):
            merges = json.loads((a.link_root / ds / f"merges.thr{float(thr):g}.json").read_text())
            c = defaultdict(int)
            sims = {"correct": [], "wrong": []}
            for sid, m in merges.items():
                vec = overlap_vectors(hyp[sid], ref[sid])
                ids = {g for _, _, g in hyp[sid]}
                c["sessions"] += 1
                c["global_ids"] += len(ids)
                c["no_embedding"] += len(m["no_embedding"])
                merged_away = set()
                for step in m["log"]:
                    va = sum(vec[g] for g in step["a"])
                    vb = sum(vec[g] for g in step["b"])
                    c["pairs"] += 1
                    merged_away |= set(step["b"])
                    if not va.any() or not vb.any():
                        c["undetermined"] += 1
                        continue
                    ok = int(np.argmax(va)) == int(np.argmax(vb))
                    c["correct" if ok else "wrong"] += 1
                    sims["correct" if ok else "wrong"].append(step["sim"])
                c["ids_after"] += len(ids) - len(merged_away)
            det = c["correct"] + c["wrong"]
            report[ds][thr] = {
                **c,
                "precision": c["correct"] / det if det else None,
                "mean_sim_correct": float(np.mean(sims["correct"])) if sims["correct"] else None,
                "mean_sim_wrong": float(np.mean(sims["wrong"])) if sims["wrong"] else None,
            }
            print(ds, thr, report[ds][thr], flush=True)
    if a.json:
        a.json.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
