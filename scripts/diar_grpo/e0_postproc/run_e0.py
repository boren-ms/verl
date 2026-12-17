"""diar-grpo E0 driver: post-process B0 outputs, score with meeting_eval, and analyse FA.

For each run x dataset x variant:
  1. postproc.py -> <work>/out/<run>/<ds>/<variant>/details.jsonl (+ stats.json)
  2. vibevoice_asr.meeting_eval --lenient-parse (unchanged scorer, scoring venv) -> .../score/
  3. DavidAI only: davidai_score.py (RL-metric WER / WDER / DER c0-all) -> .../davidai-rl/
  4. frame analysis (10 ms, collar 0, overlap included, as _protocol analyze.py):
     FA intervals (merged over gaps <= 0.3 s, >= 0.5 s kept) and the share of FA time in
     intervals < 2 s; each raw FA run is also labelled "interior" (hypothesis speech of the
     same speaker on both sides: an unsplit pause) or "edge" (a segment boundary overshoot), at
     collar 0 and on an approximate c0.25 / no-overlap mask (+-0.25 s around reference boundaries
     and reference-overlap frames removed), the latter reported in pp of md-eval c0.25 scored time.

usage: run_e0.py WORK_DIR [--runs r1,r2] [--datasets d1,d2] [--variants P0,P1,P1@a0.2] [--jobs N]
       (a variant "P1@a0.2@s0.4@p0.1" runs P1 with --alpha 0.2 --min-sil 0.4 --pad 0.1 into its own directory;
        "@r20" uses the per-segment relative threshold --rel-db 20)
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# Self-contained B0 root (see README): scores/<run>/<ds>.details.jsonl (B0 merged decode outputs),
# prepared/<ds>/reference.{rttm,seglst.json,uem}, code/ (verl 1bad504e8 plugins/), scoring/.venv
# (MeetEval 0.4.3), qwen2_audio_eval/, scripts/davidai_score.py, davidai/davidai_test.src.jsonl.
B0 = Path(os.environ.get("E0_B0_ROOT", "/home/boren/data/diar-grpo-e0/b0root"))
B0_REPO = B0 / "code"
SCORE_PY = str(B0 / "scoring/.venv/bin/python")
PYPATH = f"{B0_REPO}/plugins/vibevoice_asr/src:{B0_REPO}/plugins/phimm/src:{B0_REPO}"
RUNS = ["b0-hf-fa2-b1-loop-mean-s0-20261210-r3", "b0-hf-fa2-b1-loop-mean-s1-20261210-r3"]
LANG = {
    "davidai-test": "en",
    "ami-dev": "en",
    "ami-ihm": "en",
    "ami-sdm": "en",
    "aishell4-test": "zh",
    "alimeeting-test": "zh",
    "alimeeting-eval": "zh",
}
FPS = 100


def audio_dir(work, ds):
    return {
        "davidai-test": work / "audio/davidai-test",
        "ami-dev": work / "audio/ami-dev",
        "ami-ihm": work / "audio/paper-ami/ihm",
        "ami-sdm": work / "audio/paper-ami/sdm",
    }.get(ds, work / "audio" / ds)


def sh(cmd, log, env_extra=None):
    env = {
        "PYTHONPATH": PYPATH,
        "PATH": "/usr/bin:/bin:" + os.path.dirname(sys.executable),
        "HOME": os.environ.get("HOME", "/tmp"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4"),
        **{k: os.environ[k] for k in ("E0_DEVICE", "E0_THREADS") if k in os.environ},
        **(env_extra or {}),
    }
    with open(log, "a") as fh:
        subprocess.run(cmd, check=True, env=env, stdout=fh, stderr=subprocess.STDOUT)


def process(work, run, ds, variant, extra):
    d = work / "out" / run / ds / variant
    d.mkdir(parents=True, exist_ok=True)
    log = d / "log.txt"
    det = d / "details.jsonl"
    if not (d / "stats.json").exists():
        base, *opts = variant.split("@")
        for o in opts:  # sweep options: a<alpha>, s<min_sil>, p<pad>, r<rel_db>
            extra = [*extra, {"a": "--alpha", "s": "--min-sil", "p": "--pad", "r": "--rel-db"}[o[0]], o[1:]]
        if base == "P3":
            extra = [*extra, "--align-cache", str(work / "align_cache" / f"{ds}.jsonl")]
            (work / "align_cache").mkdir(exist_ok=True)
        sh(
            [
                sys.executable,
                str(HERE / "postproc.py"),
                "--variant",
                base,
                "--details",
                str(B0 / "scores" / run / f"{ds}.details.jsonl"),
                "--audio-dir",
                str(audio_dir(work, ds)),
                "--lang",
                LANG[ds],
                "--out",
                str(det),
                "--stats",
                str(d / "stats.json"),
                *extra,
            ],
            log,
        )
    prep = B0 / "prepared" / ds
    if not (d / "score/summary.json").exists():
        subprocess.run(["rm", "-rf", str(d / "score")])
        sh(
            [
                SCORE_PY,
                "-m",
                "vibevoice_asr.meeting_eval",
                "--details",
                str(det),
                "--reference-seglst",
                str(prep / "reference.seglst.json"),
                "--reference-rttm",
                str(prep / "reference.rttm"),
                "--uem",
                str(prep / "reference.uem"),
                "--language",
                LANG[ds],
                "--lenient-parse",
                "--qwen-eval-dir",
                str(B0 / "qwen2_audio_eval"),
                "--output-dir",
                str(d / "score"),
            ],
            log,
        )
    if ds == "davidai-test" and not (d / "davidai-rl/scores.json").exists():
        sh([SCORE_PY, str(B0 / "scripts/davidai_score.py"), str(d / "davidai-rl"), f"{variant}=details:{det}"], log)
    return analyse(work, run, ds, variant)


# ---------------------------------------------------------------- frame analysis
def read_rttm(path):
    out = defaultdict(lambda: defaultdict(list))
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if p and p[0] == "SPEAKER" and float(p[4]) > 0:
            s = float(p[3])
            out[p[1]][p[7]].append((s, s + float(p[4])))
    return out


def read_uem(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if p:
            out.setdefault(p[0], []).append((float(p[2]), float(p[3])))
    return out


def raster(turns, n, lo, hi):
    a = np.zeros(n, dtype=bool)
    for s, e in turns:
        s, e = max(s, lo), min(e, hi)
        if e > s:
            a[int(round(s * FPS)) : int(round(e * FPS))] = True
    return a


def runs(mask):
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def session_fa(ref, hyp, uem):
    lo, hi = min(s for s, _ in uem), max(e for _, e in uem)
    n = int(round(hi * FPS)) + 1
    sc = raster(uem, n, lo, hi)
    R = {k: raster(v, n, lo, hi) & sc for k, v in ref.items()}
    H = {k: raster(v, n, lo, hi) & sc for k, v in hyp.items()}
    nref = sum((x.astype(np.int16) for x in R.values()), np.zeros(n, np.int16))
    nhyp = sum((x.astype(np.int16) for x in H.values()), np.zeros(n, np.int16))
    fa_frames = np.maximum(nhyp - nref, 0) * sc
    # FA intervals as analyze.py: hypothesis speech where no reference speaker is active
    famask = sc & (nref == 0) & (nhyp > 0)
    merged = []
    for s, e in runs(famask):
        if merged and s - merged[-1][1] <= int(0.3 * FPS):
            merged[-1][1] = e
        else:
            merged.append([s, e])
    iv = [nhyp[s:e][famask[s:e]].sum() / FPS for s, e in merged]
    iv = [x for x in iv if x >= 0.5]
    # approximate md-eval c0.25 / no-overlap scoring mask: drop +-0.25 s around every reference
    # boundary and reference-overlap frames
    sc25 = sc & (nref <= 1)
    c = int(round(0.25 * FPS))
    for v in ref.values():
        for s, e in v:
            for t in (s, e):
                i = int(round(t * FPS))
                sc25[max(0, i - c) : i + c] = False
    # interior vs edge: per hypothesis speaker, FA runs (that speaker active, no reference) with that
    # speaker active right before and right after -> pause inside a hypothesis segment (not split);
    # otherwise the run touches a hypothesis segment boundary (boundary overshoot)
    interior = edge = i25 = e25 = 0.0
    for k, h in H.items():
        m = h & (nref == 0) & sc
        for s, e in runs(m):
            dur, dur25 = (e - s) / FPS, np.count_nonzero(sc25[s:e]) / FPS
            if s > 0 and e < n and h[s - 1] and h[e]:
                interior += dur
                i25 += dur25
            else:
                edge += dur
                e25 += dur25
    return dict(
        fa_c0_s=fa_frames.sum() / FPS,
        fa_iv=iv,
        fa_interior_s=interior,
        fa_edge_s=edge,
        fa25_interior_s=i25,
        fa25_edge_s=e25,
        fa25_approx_s=(np.maximum(nhyp - nref, 0) * sc25).sum() / FPS,
    )


def analyse(work, run, ds, variant):
    d = work / "out" / run / ds / variant
    if (d / "analysis.json").exists():
        return json.loads((d / "analysis.json").read_text())
    prep = B0 / "prepared" / ds
    sc = json.loads((d / "score/scores.json").read_text())
    ref, hyp, uem = (
        read_rttm(prep / "reference.rttm"),
        read_rttm(d / "score/hypothesis.rttm"),
        read_uem(prep / "reference.uem"),
    )
    per = []
    tot = defaultdict(float)
    ivs = []
    for sid in sc["sessions"]:
        f = session_fa(ref.get(sid, {}), hyp.get(sid, {}), uem[sid])
        segs = [e - s for v in hyp.get(sid, {}).values() for s, e in v]
        a25 = sc["der"]["collar0.25_nooverlap"]["per_session"][sid]
        a0 = sc["der"]["collar0_all"]["per_session"][sid]
        m = sc["metrics"]
        row = dict(
            run=run,
            dataset=ds,
            variant=variant,
            session=sid,
            c25_scored_s=a25["scored_speaker_time"],
            c25_miss_s=a25["missed_speaker_time"],
            c25_fa_s=a25["falarm_speaker_time"],
            c25_conf_s=a25["speaker_error_time"],
            c0_scored_s=a0["scored_speaker_time"],
            c0_miss_s=a0["missed_speaker_time"],
            c0_fa_s=a0["falarm_speaker_time"],
            c0_conf_s=a0["speaker_error_time"],
            cpwer_err=m["cpwer"]["per_session"][sid]["errors"],
            cpwer_len=m["cpwer"]["per_session"][sid]["length"],
            orc_err=m["orcwer_greedy"]["per_session"][sid]["errors"],
            wer_err=m["wer"]["per_session"][sid]["errors"],
            wer_len=m["wer"]["per_session"][sid]["length"],
            hyp_segments=len(segs),
            hyp_speech_s=round(sum(segs), 2),
            fa_lt2_s=round(sum(x for x in f["fa_iv"] if x < 2), 2),
            fa_iv_s=round(sum(f["fa_iv"]), 2),
            fa_interior_s=round(f["fa_interior_s"], 2),
            fa_edge_s=round(f["fa_edge_s"], 2),
            fa25_interior_s=round(f["fa25_interior_s"], 2),
            fa25_edge_s=round(f["fa25_edge_s"], 2),
            fa25_approx_s=round(f["fa25_approx_s"], 2),
        )
        per.append({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
        for k in (
            "hyp_segments",
            "hyp_speech_s",
            "fa_lt2_s",
            "fa_iv_s",
            "fa_interior_s",
            "fa_edge_s",
            "fa25_interior_s",
            "fa25_edge_s",
            "fa25_approx_s",
            "c25_fa_s",
            "c25_scored_s",
        ):
            tot[k] += row[k]
        ivs.extend(f["fa_iv"])
    agg = {}
    for key, name in (("collar0.25_nooverlap", "c25"), ("collar0_all", "c0")):
        a = sc["der"][key]["aggregate"]
        t = a["scored_speaker_time"]
        agg.update(
            {
                f"{name}_der": 100 * a["error_rate"],
                f"{name}_miss": 100 * a["missed_speaker_time"] / t,
                f"{name}_fa": 100 * a["falarm_speaker_time"] / t,
                f"{name}_conf": 100 * a["speaker_error_time"] / t,
            }
        )
    for k in ("wer", "orcwer_greedy", "cpwer", "tcpwer_collar5"):
        agg[k] = 100 * sc["metrics"][k]["aggregate"]["error_rate"]
    if (d / "davidai-rl/scores.json").exists():
        rl = json.loads((d / "davidai-rl/scores.json").read_text())
        agg["rl"] = rl
    stats = json.loads((d / "stats.json").read_text())
    agg.update(
        run=run,
        dataset=ds,
        variant=variant,
        hyp_segments=int(tot["hyp_segments"]),
        mean_seg_s=tot["hyp_speech_s"] / max(tot["hyp_segments"], 1),
        hyp_speech_s=tot["hyp_speech_s"],
        fa_lt2_share=100 * tot["fa_lt2_s"] / max(tot["fa_iv_s"], 1e-9),
        fa_intervals=len(ivs),
        fa_interior_share=100 * tot["fa_interior_s"] / max(tot["fa_interior_s"] + tot["fa_edge_s"], 1e-9),
        fa25_interior_pp=100 * tot["fa25_interior_s"] / tot["c25_scored_s"],
        fa25_edge_pp=100 * tot["fa25_edge_s"] / tot["c25_scored_s"],
        fa25_approx_pp=100 * tot["fa25_approx_s"] / tot["c25_scored_s"],
        stats=stats,
    )
    with open(d / "per_session.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per[0]))
        w.writeheader()
        w.writerows(per)
    (d / "analysis.json").write_text(json.dumps(agg, indent=1))
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("--runs", default=",".join(RUNS))
    ap.add_argument("--datasets", default="davidai-test,ami-dev")
    ap.add_argument("--variants", default="P0,P1,P2,P4")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("extra", nargs="*", help="extra postproc.py args after --")
    args = ap.parse_args()
    todo = [
        (r, ds, v) for r in args.runs.split(",") for ds in args.datasets.split(",") for v in args.variants.split(",")
    ]
    with ProcessPoolExecutor(args.jobs) as ex:
        futs = {ex.submit(process, args.work, r, ds, v, args.extra): (r, ds, v) for r, ds, v in todo}
        for fu in as_completed(futs):
            r, ds, v = futs[fu]
            try:
                a = fu.result()
                print(
                    f"{r[-14:]} {ds} {v}: c25 {a['c25_der']:.2f} (m {a['c25_miss']:.2f} fa {a['c25_fa']:.2f} "
                    f"c {a['c25_conf']:.2f}) c0 {a['c0_der']:.2f} cpWER {a['cpwer']:.2f} segs {a['hyp_segments']} "
                    f"mean {a['mean_seg_s']:.2f}s fa<2s {a['fa_lt2_share']:.0f}% interior {a['fa_interior_share']:.0f}% "
                    f"c25~ fa {a['fa25_approx_pp']:.2f} = int {a['fa25_interior_pp']:.2f} + edge {a['fa25_edge_pp']:.2f}",
                    flush=True,
                )
            except Exception as e:  # noqa: BLE001
                print("FAIL", r, ds, v, repr(e), flush=True)


if __name__ == "__main__":
    main()
