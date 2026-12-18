"""Split speaker confusion into within-window and cross-window (identity linking) parts.

usage: python confusion_split.py SCORES_ROOT SYSTEMS DATASETS --rttm DATASET=PATH ... [--json OUT]

Own frame-level computation (10 ms, no collar), not md-eval: only frames where the reference
has exactly one speaker and the hypothesis has exactly one speaker count. ``global``: confusion
under the best one-to-one hyp->ref mapping over the whole session (Hungarian). ``window_oracle``:
the same mapping chosen separately inside every 90 s window, i.e. what is left if every window
were linked perfectly. ``cross_window`` = global - window_oracle. ``split`` = reference time not
on the hypothesis speaker that holds most of that reference speaker (one person spread over
several global ids); ``impure`` = hypothesis time not on the reference speaker that holds most of
that hypothesis id (several people merged into one id; a merge-only post-process cannot lower it);
``ids_per_ref`` = hypothesis ids holding >= 5 % of a reference speaker's time.
Rates are % of the reference single-speaker time.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from exemplar_audit import load_rttm
from scipy.optimize import linear_sum_assignment

STEP, WIN = 0.01, 90.0


def frames(segs, n):
    labels = sorted({k for _, _, k in segs})
    idx = {k: i for i, k in enumerate(labels)}
    m = np.zeros((n, max(len(labels), 1)), bool)
    for a, b, k in segs:
        m[int(round(a / STEP)) : int(round(b / STEP)), idx[k]] = True
    return m


def confusion(ref, hyp):
    """frames: bool matrices (T, R), (T, H) restricted to single/single frames."""
    if not len(ref):
        return 0
    r, h = ref.argmax(1), hyp.argmax(1)
    cnt = np.zeros((ref.shape[1], hyp.shape[1]))
    np.add.at(cnt, (r, h), 1)
    ri, hi = linear_sum_assignment(-cnt)
    return len(r) - cnt[ri, hi].sum()


def session(ref_segs, hyp_segs):
    end = max([b for _, b, _ in ref_segs] + [b for _, b, _ in hyp_segs]) + 1
    n = int(end / STEP) + 1
    R, H = frames(ref_segs, n), frames(hyp_segs, n)
    ok = (R.sum(1) == 1) & (H.sum(1) == 1)
    total = (R.sum(1) == 1).sum()
    g = confusion(R[ok], H[ok])
    cnt = np.zeros((R.shape[1], H.shape[1]))
    np.add.at(cnt, (R[ok].argmax(1), H[ok].argmax(1)), 1)
    split = (cnt.sum(1) - cnt.max(1)).sum()
    impure = (cnt.sum(0) - cnt.max(0)).sum()
    tot_r = np.maximum(cnt.sum(1, keepdims=True), 1)
    ids = ((cnt / tot_r) >= 0.05).sum(1)[cnt.sum(1) > 0]
    w = 0
    per = int(WIN / STEP)
    for s in range(0, n, per):
        sl = slice(s, s + per)
        k = ok[sl]
        w += confusion(R[sl][k], H[sl][k])
    return g, w, total, split, list(ids), impure


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scores_root", type=Path)
    p.add_argument("systems")
    p.add_argument("datasets")
    p.add_argument("--rttm", action="append", default=[])
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    rttms = dict(x.split("=", 1) for x in a.rttm)
    report = defaultdict(dict)
    for ds in a.datasets.split(","):
        ref = load_rttm(rttms[ds])
        for sysname in a.systems.split(","):
            G = W = T = S = P = 0
            ids = []
            for line in open(a.scores_root / sysname / ds / "details.jsonl"):
                d = json.loads(line)
                hyp = [
                    (s["Start"], s["End"], s["Speaker"]) for s in json.loads(d["raw_response"]) if s["End"] > s["Start"]
                ]
                g, w, t, sp, i, im = session(ref[d["id"]], hyp)
                G, W, T, S, P = G + g, W + w, T + t, S + sp, P + im
                ids += i
            report[ds][sysname] = {
                "global_conf_pct": 100 * G / T,
                "window_oracle_conf_pct": 100 * W / T,
                "cross_window_conf_pct": 100 * (G - W) / T,
                "split_pct": 100 * S / T,
                "impure_pct": 100 * P / T,
                "ids_per_ref": float(np.mean(ids)),
            }
            print(ds, sysname, {k: round(v, 2) for k, v in report[ds][sysname].items()}, flush=True)
    if a.json:
        a.json.write_text(json.dumps(report, indent=2))
