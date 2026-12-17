"""[base-model-compare copy of vibevoice-davidai-eval davidai_score.py: manifest path fixed, MeetEval speaker guards lifted]
Score VibeVoice DavidAI test outputs with three scorers.

A) RL scorer: vibevoice_asr.reward.diarization_reward (zero-collar, overlap-inclusive exact DER,
   HF-English WER, WDER), pooled over recordings exactly as the RL validation (p_err).
B) MeetEval 0.4.3: md-eval-22 DER (collar 0 / all and collar 0.25 / no overlap) with miss/FA/confusion,
   concatenated WER, greedy ORC-WER, cpWER, tcpWER (collar 5 s / 2 s; reference words carry no times,
   so they are spread over that speaker's reference segments by duration: APPROXIMATE).
C) Writes prepared inputs for the official David AI scorer (davidai_official.py, separate venv).

usage: davidai_score.py OUT_DIR NAME=details:<glob> | NAME=step0:<jsonl> ...
"""

import ast
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

MANIFEST = Path("/home/boren/orca/workspaces/verl/vibevoice-paper-repro/tmp/vvrepro/davidai/davidai_test.src.jsonl")
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

import vibevoice_asr.meeting_eval as me  # noqa: E402
from recipe.phimm.utils.open_asr_normalizer.hf_english_normalizer import _HFEnglishTextNormalizer  # noqa: E402
from vibevoice_asr.reward import NON_SPEECH_EVENTS, diarization_reward  # noqa: E402
from vibevoice_asr.transcription import NON_SPEECH_TAGS  # noqa: E402

me.LENIENT = True
# cpWER keeps the HF English normalizer of the original reports (main's ASR WER moved to upstream).
_hf_english_normalizer = _HFEnglishTextNormalizer()
# base-model-compare: windowed systems exceed MeetEval speaker-count guards (results unchanged otherwise)
me.lift_meeteval_speaker_guards()


def lit(v):
    return ast.literal_eval(v) if isinstance(v, str) else v


src = {}
for line in open(MANIFEST):
    r = json.loads(line)
    for k in ("reference_segments", "speaker_count_segments", "reference_words"):
        r[k] = lit(r[k])
    src[r["id"]] = r
SESSIONS = sorted(src)


def load_system(spec):
    kind, path = spec.split(":", 1)
    rows = {}
    if kind == "details":
        for p in sorted(glob.glob(path)):
            for line in open(p):
                if line.strip():
                    d = json.loads(line)
                    rows[d["id"]] = {"raw": d.get("raw_response") or "", "truncated": bool(d.get("truncated")),
                                     "recovery": d.get("loop_recovery")}
    elif kind == "step0":
        for line in open(path):
            r = json.loads(line)
            d = json.loads(r["asr_detail"])
            rows[d["parent_info"]["id"]] = {"raw": d["segment_outputs"][0], "truncated": False, "recovery": None}
    else:
        raise ValueError(kind)
    if set(rows) != set(SESSIONS):
        raise SystemExit(f"{spec}: coverage {len(rows)}/{len(SESSIONS)} missing={sorted(set(SESSIONS) - set(rows))[:5]}")
    return rows


def strip_header(raw):
    return raw.split("\n", 1)[1] if raw.lstrip().startswith("assistant") and "\n" in raw else raw


def rl_score(rows):
    keys = ["n_err", "n_ref", "der_n_err", "der_n_ref", "der_n_miss", "der_n_fa", "der_n_confusion", "wder_n_err", "wder_n_ref"]
    tot = dict.fromkeys(keys, 0.0)
    invalid = repaired = 0
    for sid in SESSIONS:
        row, info = rows[sid], src[sid]
        out = diarization_reward(row["raw"], info["text"], extra_info=info)
        if out.get("invalid_output"):
            # Retry once with only delimiter closing of truncated output (no content repair).
            try:
                fixed = me.close_truncated_json(strip_header(row["raw"]))
                out2 = diarization_reward(fixed, info["text"], extra_info=info)
                if not out2.get("invalid_output"):
                    out, repaired = out2, repaired + 1
                else:
                    invalid += 1
            except Exception:
                invalid += 1
        for k in keys:
            tot[k] += out[k] or 0
    return {
        "WER": 100 * tot["n_err"] / tot["n_ref"], "DER": 100 * tot["der_n_err"] / tot["der_n_ref"],
        "DER_miss": 100 * tot["der_n_miss"] / tot["der_n_ref"], "DER_fa": 100 * tot["der_n_fa"] / tot["der_n_ref"],
        "DER_conf": 100 * tot["der_n_confusion"] / tot["der_n_ref"],
        "WDER": 100 * tot["wder_n_err"] / tot["wder_n_ref"], "invalid_outputs": invalid, "repaired_truncated": repaired,
        "counts": tot,
    }


def segments_of(row):
    segs, failure = me.parse_row({"raw_response": row["raw"], "truncated": row["truncated"]})
    return segs, failure


def norm(text):
    return _hf_english_normalizer(text.strip()).split()


def reference_seglst(sid):
    info = src[sid]
    words = defaultdict(list)
    for w in info["reference_words"]:
        words[w["speaker"]].extend(norm(w["text"]))
    segs = defaultdict(list)
    for s in info["reference_segments"]:
        segs[s["speaker"]].append((s["start_s"], s["end_s"]))
    out = []
    for spk, ws in words.items():
        ss = sorted(segs.get(spk, []))
        if not ss:
            out.append({"session_id": sid, "speaker": spk, "start_time": 0.0, "end_time": info["evaluation_duration_s"], "words": " ".join(ws)})
            continue
        total = sum(e - s for s, e in ss)
        cum, k = 0.0, 0
        for s, e in ss:
            cum += e - s
            j = round(len(ws) * cum / total)
            if j > k:
                out.append({"session_id": sid, "speaker": spk, "start_time": s, "end_time": e, "words": " ".join(ws[k:j])})
            k = max(k, j)
    return out


results = {}
prepared = {}
for spec_arg in sys.argv[2:]:
    name, spec = spec_arg.split("=", 1)
    rows = load_system(spec)
    res = {"rl_scorer": rl_score(rows)}
    ref_rttm, hyp_rttm, uem, ref_sl, hyp_sl, audit, prep = [], [], [], [], [], {}, []
    for sid in SESSIONS:
        info = src[sid]
        dur = info["evaluation_duration_s"]
        uem.append(f"{sid} 1 0.000 {dur:.3f}")
        for s in info["reference_segments"]:
            ref_rttm.append(f"SPEAKER {sid} 1 {s['start_s']:.3f} {s['end_s'] - s['start_s']:.3f} <NA> <NA> {s['speaker']} <NA> <NA>")
        ref_sl += reference_seglst(sid)
        segs, failure = segments_of(rows[sid])
        audit[sid] = {"failure": failure, "segments": len(segs), "truncated": rows[sid]["truncated"],
                      "recovery_attempts": len(rows[sid]["recovery"] or [])}
        hyp_prep = []
        for s in segs:
            text = s["text"].strip()
            if text.lower() in NON_SPEECH_TAGS:
                continue
            spk = "<unassigned>" if s.get("speaker") is None else str(s["speaker"])
            if text.lower() not in NON_SPEECH_EVENTS and s["end_s"] > s["start_s"]:
                hyp_rttm.append(f"SPEAKER {sid} 1 {s['start_s']:.3f} {s['end_s'] - s['start_s']:.3f} <NA> <NA> {spk} <NA> <NA>")
            hyp_sl.append({"session_id": sid, "speaker": spk, "start_time": s["start_s"], "end_time": max(s["end_s"], s["start_s"]),
                           "words": " ".join(norm(text))})
            hyp_prep.append({"speaker": spk, "start_s": s["start_s"], "end_s": s["end_s"], "text": text})
        prep.append({"id": sid, "segments": hyp_prep})
    for fname, lines in (("ref.rttm", ref_rttm), ("hyp.rttm", hyp_rttm), ("ref.uem", uem)):
        (OUT / f"{name}.{fname}").write_text("\n".join(lines) + "\n")
    import meeteval

    R = meeteval.io.RTTM.load(OUT / f"{name}.ref.rttm")
    H = meeteval.io.RTTM.load(OUT / f"{name}.hyp.rttm")
    U = meeteval.io.UEM.load(OUT / f"{name}.ref.uem")
    me.DER_SETTINGS = [(0.0, "all"), (0.25, "nooverlap"), (0.25, "all"), (0.0, "nooverlap")]
    der = me.score_der(R, H, U, SESSIONS)
    def der_row(a):
        t = a["scored_speaker_time"]
        return {"DER": round(100 * (a["missed_speaker_time"] + a["falarm_speaker_time"] + a["speaker_error_time"]) / t, 3),
                "miss": round(100 * a["missed_speaker_time"] / t, 3), "fa": round(100 * a["falarm_speaker_time"] / t, 3),
                "conf": round(100 * a["speaker_error_time"] / t, 3), "scored_speaker_time_s": round(t, 1)}

    res["meeteval_der"] = {k: der_row(v["aggregate"]) for k, v in der.items()}
    from meeteval.io import SegLST

    wer = me.score_wer(ref_sl, hyp_sl, SESSIONS)
    res["meeteval_wer"] = {k: round(100 * me._aggregate(v).error_rate, 3) for k, v in wer.items()}
    res["audit"] = {
        "parse_failures": sum(bool(a["failure"]) and not a["segments"] for a in audit.values()),
        "parse_notes": {k: a["failure"] for k, a in audit.items() if a["failure"]},
        "truncated": sum(a["truncated"] for a in audit.values()),
        "sessions_with_recovery_retry": sum(a["recovery_attempts"] > 1 for a in audit.values()),
    }
    results[name] = res
    prepared[name] = prep
    print(name, json.dumps({k: v for k, v in res.items() if k != "rl_scorer"} | {"rl": {k: v for k, v in res["rl_scorer"].items() if k != "counts"}}), flush=True)

ref_prep = [{"id": sid, "evaluation_duration_s": src[sid]["evaluation_duration_s"], "mixed_text": src[sid]["text"],
             "reference_words": src[sid]["reference_words"], "reference_segments": src[sid]["reference_segments"],
             "speaker_count_segments": src[sid]["speaker_count_segments"]} for sid in SESSIONS]
(OUT / "official_inputs.json").write_text(json.dumps({"reference": ref_prep, "systems": prepared}))
(OUT / "scores.json").write_text(json.dumps(results, indent=1))
print("WROTE", OUT)
