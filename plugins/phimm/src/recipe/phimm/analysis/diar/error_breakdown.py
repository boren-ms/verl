"""Frame-level (10 ms) diarization error breakdown: miss / FA / confusion by session, window, overlap.

md-eval style, zero collar, overlap included, optimal one-to-one speaker
mapping per session (Hungarian on frame overlap). Per session it reports the
DER terms (cross-checked against MeetEval collar-0 "all" when ``--scores`` is
given), overlap ratio, speaker counts, loop/truncation flags from decoder
details and cpWER/ORC counts from ``meeting_eval``'s ``scores.json``. It also
writes per-window (default 30 s) terms, contiguous false-alarm intervals, and
bucket summaries: window / session overlap ratio (0, 0-10%, 10-30%, >30%),
speaker-count error (correct / under / over) and the "at most one speaker per
frame" miss floor.

Source: asr-exp-results ``_protocol/scripts/b0-error-analysis/analyze.py``
(B0 error analysis, 2026-12-10) and the bucket tables of ``build_report.py``.
Changes: one dataset per call with explicit paths instead of the B0 directory
layout; summaries are computed here (JSON) instead of in the report builder.

Example::

    python -m recipe.phimm.analysis.diar.error_breakdown --reference-rttm prepared/ami-ihm/reference.rttm \\
        --uem prepared/ami-ihm/reference.uem --hypothesis-rttm scores/ami-ihm/hypothesis.rttm \\
        --scores scores/ami-ihm/scores.json --details scores/ami-ihm.details.jsonl --out-dir breakdown/ami-ihm
"""

import argparse
import ast
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from recipe.phimm.analysis._io import read_jsonl, require, write_csv, write_json

FPS = 100
OVERLAP_BUCKETS = ("0", "0-10%", "10-30%", ">30%")


def read_rttm(path):
    out = defaultdict(lambda: defaultdict(list))
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if p and p[0] == "SPEAKER":
            s, d = float(p[3]), float(p[4])
            if d > 0:
                out[p[1]][p[7]].append((s, s + d))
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
    """[start, end) frame indices of True runs."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def session_frames(ref, hyp, uem):
    """Frame counts of reference / hypothesis / correctly mapped speakers for one session."""
    from scipy.optimize import linear_sum_assignment

    lo = min(s for s, _ in uem)
    hi = max(e for _, e in uem)
    n = int(round(hi * FPS)) + 1
    scored = raster(uem, n, lo, hi)
    R = {k: raster(v, n, lo, hi) & scored for k, v in ref.items()}
    H = {k: raster(v, n, lo, hi) & scored for k, v in hyp.items()}
    rk, hk = sorted(R), sorted(H)
    nref = sum((R[k].astype(np.int16) for k in rk), np.zeros(n, np.int16))
    nhyp = sum((H[k].astype(np.int16) for k in hk), np.zeros(n, np.int16))
    ncor = np.zeros(n, np.int16)
    mapping = {}
    if rk and hk:
        M = np.array([[np.count_nonzero(R[a] & H[b]) for b in hk] for a in rk])
        ri, ci = linear_sum_assignment(-M)
        for i, j in zip(ri, ci, strict=True):
            if M[i, j] > 0:
                mapping[rk[i]] = hk[j]
                ncor += (R[rk[i]] & H[hk[j]]).astype(np.int16)
    return dict(n=n, scored=scored, nref=nref, nhyp=nhyp, ncor=ncor, mapping=mapping, lo=lo, hi=hi)


def der_terms(f, sl=None):
    """Seconds of reference speaker time, miss, FA, confusion, speech and overlap in ``sl``."""
    sl = slice(None) if sl is None else sl
    sc = f["scored"][sl]
    nref, nhyp, ncor = f["nref"][sl][sc], f["nhyp"][sl][sc], f["ncor"][sl][sc]
    return dict(
        ref_speaker_s=nref.sum() / FPS,
        miss_s=np.maximum(nref - nhyp, 0).sum() / FPS,
        fa_s=np.maximum(nhyp - nref, 0).sum() / FPS,
        conf_s=(np.minimum(nref, nhyp) - ncor).sum() / FPS,
        speech_s=np.count_nonzero(nref >= 1) / FPS,
        overlap_s=np.count_nonzero(nref >= 2) / FPS,
        scored_s=sc.sum() / FPS,
        # Lower bound on miss for a system that emits at most one speaker per frame.
        overlap_floor_s=np.maximum(nref - 1, 0).sum() / FPS,
        miss_in_overlap_s=np.maximum(nref - nhyp, 0)[nref >= 2].sum() / FPS,
    )


def loop_info(row):
    rec = row.get("loop_recovery")
    if isinstance(rec, str):
        try:
            rec = ast.literal_eval(rec)
        except (ValueError, SyntaxError):
            rec = None
    rec = rec or []
    return dict(
        loop_detected=any(a.get("loop") for a in rec),
        recovery_attempts=max(len(rec) - 1, 0),
        truncated_final=str(row.get("truncated")).lower() == "true",
        any_attempt_truncated=any(a.get("truncated") for a in rec),
        generated_tokens=int(row.get("generated_tokens") or 0),
    )


def overlap_bucket(ratio):
    if ratio is None:
        return None
    if ratio == 0:
        return "0"
    if ratio <= 0.10:
        return "0-10%"
    if ratio <= 0.30:
        return "10-30%"
    return ">30%"


def _rates(rows, prefix=""):
    ref = sum(r[f"{prefix}ref_speaker_s"] for r in rows)
    terms = {k: 100 * sum(r[f"{prefix}{k}_s"] for r in rows) / ref if ref else None for k in ("miss", "fa", "conf")}
    der = sum(terms.values()) if ref else None
    return {"n": len(rows), "ref_speaker_h": ref / 3600, "DER": der, **terms}


def _tokens(text, zh):
    text = text.lower()
    return [c for c in text if "一" <= c <= "鿿"] if zh else re.findall(r"[a-z0-9']+", text)


def analyze(ref, hyp, uem, *, scores=None, details=None, ref_seglst=None, zh=False, window=30.0, label=""):
    if details:
        from recipe.phimm.analysis.diar import meeting_eval as me

        me.LENIENT = True
    sessions = sorted(scores["sessions"]) if scores else sorted(uem)
    sess_rows, win_rows, fa_rows = [], [], []
    refseg = defaultdict(list)
    for s in ref_seglst or []:
        refseg[s["session_id"]].append(s)
    for sid in sessions:
        f = session_frames(ref.get(sid, {}), hyp.get(sid, {}), uem[sid])
        t = der_terms(f)
        row = dict(
            run=label,
            session=sid,
            duration_s=round(f["hi"] - f["lo"], 2),
            ref_speakers=len(ref.get(sid, {})),
            hyp_der_speakers=len(hyp.get(sid, {})),
            overlap_ratio=round(t["overlap_s"] / t["speech_s"], 4) if t["speech_s"] else 0.0,
            speech_ratio=round(t["speech_s"] / t["scored_s"], 4) if t["scored_s"] else 0.0,
            **{k: round(float(v), 2) for k, v in t.items()},
        )
        spoken = []
        if details and sid in details:
            parsed, _ = me.parse_row(details[sid])
            spoken = [s for s in parsed if me.is_spoken(s) and s.get("speaker") is not None]
            row["hyp_speakers"] = len({s["speaker"] for s in spoken})
            row["hyp_segments"] = len(spoken)
            row.update(loop_info(details[sid]))
        else:
            row["hyp_speakers"] = row["hyp_der_speakers"]
        if scores:
            d0 = scores["der"]["collar0_all"]["per_session"][sid]
            d25 = scores["der"]["collar0.25_nooverlap"]["per_session"][sid]
            row["c0all_der_meeteval"] = round(100 * d0["error_rate"], 3) if d0["error_rate"] is not None else None
            row.update(
                c025no_scored_s=round(d25["scored_speaker_time"], 2),
                c025no_miss_s=round(d25["missed_speaker_time"], 2),
                c025no_fa_s=round(d25["falarm_speaker_time"], 2),
                c025no_conf_s=round(d25["speaker_error_time"], 2),
            )
            m = scores["metrics"]
            for key, name in (("cpwer", "cpwer"), ("orcwer_greedy", "orc")):
                e = m[key]["per_session"][sid]
                row.update(
                    {
                        f"{name}_err": e["errors"],
                        f"{name}_len": e["length"],
                        f"{name}_ins": e["insertions"],
                        f"{name}_del": e["deletions"],
                        f"{name}_sub": e["substitutions"],
                    }
                )
            audit = scores.get("audit", {}).get(sid, {})
            row.update(parse_failure=audit.get("parse_failure"), parse_recovery=audit.get("parse_recovery"))
        sess_rows.append(row)
        for w in range(int(np.ceil((f["hi"] - f["lo"]) / window))):
            a = int(round((f["lo"] + w * window) * FPS))
            b = min(int(round((f["lo"] + (w + 1) * window) * FPS)), f["n"])
            tw = der_terms(f, slice(a, b))
            if tw["scored_s"] < 5:
                continue
            win_rows.append(
                dict(
                    run=label,
                    session=sid,
                    win_start_s=a / FPS,
                    overlap_ratio=round(tw["overlap_s"] / tw["speech_s"], 4) if tw["speech_s"] else None,
                    **{k: round(float(v), 2) for k, v in tw.items()},
                )
            )
        famask = f["scored"] & (f["nref"] == 0) & (f["nhyp"] > 0)
        merged = []
        for s, e in runs(famask):
            if merged and s - merged[-1][1] <= int(0.3 * FPS):
                merged[-1][1] = e
            else:
                merged.append([s, e])
        for s, e in merged:
            fa_s = f["nhyp"][s:e][famask[s:e]].sum() / FPS
            if fa_s < 0.5:
                continue
            st, en = s / FPS, e / FPS
            inside = [x for x in spoken if x["end_s"] > st and x["start_s"] < en]
            near = sorted(
                (x for x in refseg[sid] if x["end_time"] > st - 3 and x["start_time"] < en + 3),
                key=lambda x: x["start_time"],
            )
            hyp_tok = [w for x in inside for w in _tokens(x["text"], zh)]
            ref_tok = {w for x in near for w in _tokens(x["words"], zh)}
            covered = sum(w in ref_tok for w in hyp_tok) / len(hyp_tok) if hyp_tok and near else None
            fa_rows.append(
                dict(
                    run=label,
                    session=sid,
                    start_s=round(st, 2),
                    end_s=round(en, 2),
                    fa_s=round(fa_s, 2),
                    near_start=st < f["lo"] + 60,
                    near_end=en > f["hi"] - 60,
                    hyp_text=" | ".join(f"[{x['speaker']}] {x['text'].strip()}" for x in inside)[:600],
                    ref_text_pm3s=" | ".join(f"[{x['speaker']}] {x['words']}" for x in near)[:600],
                    hyp_token_in_nearby_ref=None if covered is None else round(covered, 2),
                )
            )
    return sess_rows, win_rows, fa_rows


def summarize(sess_rows, win_rows, fa_rows, scores=None):
    tot = {
        k: sum(r[k] for r in sess_rows)
        for k in ("ref_speaker_s", "miss_s", "fa_s", "conf_s", "overlap_floor_s", "miss_in_overlap_s")
    }
    ref = tot["ref_speaker_s"]
    out = {
        "frame_c0_all": _rates(sess_rows),
        "miss_floor": {
            "c0_miss_pct": 100 * tot["miss_s"] / ref,
            "overlap_floor_pct": 100 * tot["overlap_floor_s"] / ref,
            "miss_in_overlap_frames_pct": 100 * tot["miss_in_overlap_s"] / ref,
            "miss_in_single_speaker_frames_pct": 100 * (tot["miss_s"] - tot["miss_in_overlap_s"]) / ref,
        },
        "window_overlap_buckets": {},
        "session_overlap_buckets": {},
        "speaker_count": {},
        "fa_intervals": {
            "count": len(fa_rows),
            "fa_s": sum(r["fa_s"] for r in fa_rows),
            "share_in_first_or_last_60s": (
                sum(r["fa_s"] for r in fa_rows if r["near_start"] or r["near_end"])
                / max(sum(r["fa_s"] for r in fa_rows), 1e-9)
            ),
        },
    }
    if scores:
        agg = scores["der"]["collar0_all"]["aggregate"]
        out["meeteval_c0_all_seconds"] = {
            k: agg[k]
            for k in ("scored_speaker_time", "missed_speaker_time", "falarm_speaker_time", "speaker_error_time")
        }
        out["frame_vs_meeteval_seconds"] = {
            "ref": ref - agg["scored_speaker_time"],
            "miss": tot["miss_s"] - agg["missed_speaker_time"],
            "fa": tot["fa_s"] - agg["falarm_speaker_time"],
            "conf": tot["conf_s"] - agg["speaker_error_time"],
        }
    for b in OVERLAP_BUCKETS:
        rows = [w for w in win_rows if w["speech_s"] > 0 and overlap_bucket(w["overlap_ratio"]) == b]
        if rows:
            out["window_overlap_buckets"][b] = _rates(rows)
        rows = [s for s in sess_rows if overlap_bucket(s["overlap_ratio"]) == b]
        if rows:
            out["session_overlap_buckets"][b] = _rates(rows)
    total_cp = sum(r.get("cpwer_err", 0) for r in sess_rows)
    for name, test in (("correct", 0), ("under", -1), ("over", 1)):
        rows = [r for r in sess_rows if np.sign(r["hyp_speakers"] - r["ref_speakers"]) == test]
        if not rows:
            continue
        entry = {"sessions": len(rows), **{k: v for k, v in _rates(rows).items() if k != "n"}}
        if "cpwer_err" in rows[0]:
            orc_len = sum(r["orc_len"] for r in rows)
            entry.update(
                cpWER=100 * sum(r["cpwer_err"] for r in rows) / sum(r["cpwer_len"] for r in rows),
                ORC=100 * sum(r["orc_err"] for r in rows) / orc_len,
                cp_minus_orc=100 * sum(r["cpwer_err"] - r["orc_err"] for r in rows) / orc_len,
                share_of_cpwer_errors=100 * sum(r["cpwer_err"] for r in rows) / total_cp if total_cp else None,
            )
        out["speaker_count"][name] = entry
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference-rttm", type=Path, required=True)
    parser.add_argument("--uem", type=Path, required=True)
    parser.add_argument("--hypothesis-rttm", type=Path, required=True, help="meeting_eval's hypothesis.rttm")
    parser.add_argument("--scores", type=Path, help="meeting_eval scores.json (MeetEval check, cpWER/ORC, audit)")
    parser.add_argument("--details", help="decoder details JSONL (loop/truncation, hypothesis text)")
    parser.add_argument("--reference-seglst", type=Path, help="reference SegLST for FA-interval context")
    parser.add_argument("--language", default="en", help="zh switches FA-interval token matching to characters")
    parser.add_argument("--window", type=float, default=30.0)
    parser.add_argument("--label", default="")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    require("scipy", "uv pip install scipy")
    scores = json.loads(args.scores.read_text()) if args.scores else None
    details = {r["id"]: r for r in read_jsonl(args.details)} if args.details else None
    ref_seglst = json.loads(args.reference_seglst.read_text()) if args.reference_seglst else None
    sess, win, fa = analyze(
        read_rttm(args.reference_rttm),
        read_rttm(args.hypothesis_rttm),
        read_uem(args.uem),
        scores=scores,
        details=details,
        ref_seglst=ref_seglst,
        zh=args.language == "zh",
        window=args.window,
        label=args.label,
    )
    summary = summarize(sess, win, fa, scores)
    for name, rows in (("per_session", sess), (f"per_window{args.window:g}s", win), ("fa_intervals", fa)):
        if rows:
            write_csv(args.out_dir / f"{name}.csv", rows)
    write_json(args.out_dir / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("frame_c0_all", "miss_floor")}, indent=1))
    if "frame_vs_meeteval_seconds" in summary:
        print("frame - MeetEval c0/all (s):", {k: round(v, 2) for k, v in summary["frame_vs_meeteval_seconds"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
