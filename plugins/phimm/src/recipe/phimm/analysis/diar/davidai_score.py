"""Score VibeVoice DavidAI test outputs with three scorers.

A) RL scorer (``analysis.diar.rl_scorer``): zero-collar, overlap-inclusive exact
   DER, English WER, WDER, pooled over recordings exactly as the RL validation.
B) MeetEval 0.4.3: md-eval-22 DER (collar 0 / all, collar 0.25 / no overlap,
   collar 0.25 / all, collar 0 / no overlap) with miss/FA/confusion,
   concatenated WER, greedy ORC-WER, cpWER, tcpWER (collar 5 s / 2 s). Reference
   words carry no times, so they are spread over that speaker's reference
   segments by duration: tcpWER is APPROXIMATE (biased high).
C) ``official_inputs.json`` for the official David AI scorer (separate venv).

Source: 9.3 KB ``davidai_score.py`` (``exp/base-model-compare``
``plugins/vibevoice_asr/experiments/base_model_compare/davidai_score.py``,
commit ``90ce35271``; = asr-exp-results ``_protocol/scripts/b0-error-analysis/
davidai_score.py`` + MeetEval speaker guards lifted). Changes: the manifest is
an argument (``--manifest`` or ``--official-inputs`` from an earlier run),
the English normalizer is explicit (``--english-normalizer``, default
``hf_english`` = the protocol B0 numbers), no import of the unmerged
``vibevoice_asr`` plugin.

Example::

    python -m recipe.phimm.analysis.diar.davidai_score --manifest davidai_test.src.jsonl \\
        --out-dir scores/davidai-rl b0=details:'results/b0/davidai-test/gpu*/details.jsonl'
"""

import argparse
import ast
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

from recipe.phimm.analysis._io import read_jsonl, require
from recipe.phimm.analysis.diar import meeting_eval as me
from recipe.phimm.analysis.diar.rl_scorer import NON_SPEECH_EVENTS, NORMALIZERS, diarization_reward, english_normalizer
from recipe.phimm.analysis.diar.transcription import NON_SPEECH_TAGS

RL_KEYS = [
    "n_err",
    "n_ref",
    "der_n_err",
    "der_n_ref",
    "der_n_miss",
    "der_n_fa",
    "der_n_confusion",
    "wder_n_err",
    "wder_n_ref",
]


def _lit(value):
    return ast.literal_eval(value) if isinstance(value, str) else value


def load_manifest(path=None, official_inputs=None):
    """``{id: row}`` with reference segments/words; from the source manifest or official_inputs.json."""
    src = {}
    if official_inputs:
        for r in json.loads(Path(official_inputs).read_text())["reference"]:
            src[r["id"]] = {**r, "text": r["mixed_text"]}
        return src
    for r in read_jsonl(path):
        for k in ("reference_segments", "speaker_count_segments", "reference_words"):
            r[k] = _lit(r[k])
        if "text" not in r:
            raise ValueError(f"manifest row {r.get('id')} has no 'text' (reference transcript)")
        src[r["id"]] = r
    return src


def load_system(spec, sessions):
    kind, path = spec.split(":", 1)
    rows = {}
    if kind == "details":
        files = sorted(glob.glob(path))
        if not files:
            raise SystemExit(f"{spec}: no files match")
        for p in files:
            for d in read_jsonl(p):
                rows[d["id"]] = {
                    "raw": d.get("raw_response") or "",
                    "truncated": bool(d.get("truncated")),
                    "recovery": d.get("loop_recovery"),
                }
    elif kind == "step0":
        for r in read_jsonl(path):
            d = json.loads(r["asr_detail"])
            rows[d["parent_info"]["id"]] = {"raw": d["segment_outputs"][0], "truncated": False, "recovery": None}
    else:
        raise ValueError(f"unknown system kind {kind!r} (details|step0)")
    if set(rows) != set(sessions):
        missing = sorted(set(sessions) - set(rows))[:5]
        raise SystemExit(f"{spec}: coverage {len(rows)}/{len(sessions)} missing={missing}")
    return rows


def _strip_header(raw):
    return raw.split("\n", 1)[1] if raw.lstrip().startswith("assistant") and "\n" in raw else raw


def rl_score(rows, src, normalize):
    tot = dict.fromkeys(RL_KEYS, 0.0)
    invalid = repaired = 0
    for sid in sorted(src):
        row, info = rows[sid], src[sid]
        out = diarization_reward(row["raw"], info["text"], extra_info=info, normalize=normalize)
        if out.get("invalid_output"):
            # Retry once with only delimiter closing of truncated output (no content repair).
            try:
                fixed = me.close_truncated_json(_strip_header(row["raw"]))
                out2 = diarization_reward(fixed, info["text"], extra_info=info, normalize=normalize)
                if not out2.get("invalid_output"):
                    out, repaired = out2, repaired + 1
                else:
                    invalid += 1
            except Exception:
                invalid += 1
        for k in RL_KEYS:
            tot[k] += out[k] or 0
    return {
        "WER": 100 * tot["n_err"] / tot["n_ref"],
        "DER": 100 * tot["der_n_err"] / tot["der_n_ref"],
        "DER_miss": 100 * tot["der_n_miss"] / tot["der_n_ref"],
        "DER_fa": 100 * tot["der_n_fa"] / tot["der_n_ref"],
        "DER_conf": 100 * tot["der_n_confusion"] / tot["der_n_ref"],
        "WDER": 100 * tot["wder_n_err"] / tot["wder_n_ref"],
        "invalid_outputs": invalid,
        "repaired_truncated": repaired,
        "counts": tot,
    }


def reference_seglst(sid, info, norm):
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
            out.append(
                {
                    "session_id": sid,
                    "speaker": spk,
                    "start_time": 0.0,
                    "end_time": info["evaluation_duration_s"],
                    "words": " ".join(ws),
                }
            )
            continue
        total = sum(e - s for s, e in ss)
        cum, k = 0.0, 0
        for s, e in ss:
            cum += e - s
            j = round(len(ws) * cum / total)
            if j > k:
                out.append(
                    {"session_id": sid, "speaker": spk, "start_time": s, "end_time": e, "words": " ".join(ws[k:j])}
                )
            k = max(k, j)
    return out


def _der_row(a):
    t = a["scored_speaker_time"]
    return {
        "DER": round(100 * (a["missed_speaker_time"] + a["falarm_speaker_time"] + a["speaker_error_time"]) / t, 3),
        "miss": round(100 * a["missed_speaker_time"] / t, 3),
        "fa": round(100 * a["falarm_speaker_time"] / t, 3),
        "conf": round(100 * a["speaker_error_time"] / t, 3),
        "scored_speaker_time_s": round(t, 1),
    }


def score_system(name, rows, src, normalizer, out):
    import meeteval

    normalize = english_normalizer(normalizer)

    def norm(text):
        return normalize(text.strip()).split()

    sessions = sorted(src)
    res = {"rl_scorer": rl_score(rows, src, normalize)}
    ref_rttm, hyp_rttm, uem, ref_sl, hyp_sl, audit, prep = [], [], [], [], [], {}, []
    for sid in sessions:
        info = src[sid]
        uem.append(f"{sid} 1 0.000 {info['evaluation_duration_s']:.3f}")
        for s in info["reference_segments"]:
            ref_rttm.append(
                f"SPEAKER {sid} 1 {s['start_s']:.3f} {s['end_s'] - s['start_s']:.3f} <NA> <NA> {s['speaker']} <NA> <NA>"
            )
        ref_sl += reference_seglst(sid, info, norm)
        segs, failure = me.parse_row({"raw_response": rows[sid]["raw"], "truncated": rows[sid]["truncated"]})
        audit[sid] = {
            "failure": failure,
            "segments": len(segs),
            "truncated": rows[sid]["truncated"],
            "recovery_attempts": len(rows[sid]["recovery"] or []),
        }
        hyp_prep = []
        for s in segs:
            text = s["text"].strip()
            if text.lower() in NON_SPEECH_TAGS:
                continue
            spk = "<unassigned>" if s.get("speaker") is None else str(s["speaker"])
            if text.lower() not in NON_SPEECH_EVENTS and s["end_s"] > s["start_s"]:
                hyp_rttm.append(
                    f"SPEAKER {sid} 1 {s['start_s']:.3f} {s['end_s'] - s['start_s']:.3f} <NA> <NA> {spk} <NA> <NA>"
                )
            hyp_sl.append(
                {
                    "session_id": sid,
                    "speaker": spk,
                    "start_time": s["start_s"],
                    "end_time": max(s["end_s"], s["start_s"]),
                    "words": " ".join(norm(text)),
                }
            )
            hyp_prep.append({"speaker": spk, "start_s": s["start_s"], "end_s": s["end_s"], "text": text})
        prep.append({"id": sid, "segments": hyp_prep})
    for fname, lines in (("ref.rttm", ref_rttm), ("hyp.rttm", hyp_rttm), ("ref.uem", uem)):
        (out / f"{name}.{fname}").write_text("\n".join(lines) + "\n")
    reference = meeteval.io.RTTM.load(out / f"{name}.ref.rttm")
    hypothesis = meeteval.io.RTTM.load(out / f"{name}.hyp.rttm")
    regions = meeteval.io.UEM.load(out / f"{name}.ref.uem")
    saved, me.DER_SETTINGS = me.DER_SETTINGS, [(0.0, "all"), (0.25, "nooverlap"), (0.25, "all"), (0.0, "nooverlap")]
    try:
        der = me.score_der(reference, hypothesis, regions, sessions)
    finally:
        me.DER_SETTINGS = saved
    res["meeteval_der"] = {k: _der_row(v["aggregate"]) for k, v in der.items()}
    wer = me.score_wer(ref_sl, hyp_sl, sessions)
    res["meeteval_wer"] = {k: round(100 * me._aggregate(v).error_rate, 3) for k, v in wer.items()}
    res["audit"] = {
        "parse_failures": sum(bool(a["failure"]) and not a["segments"] for a in audit.values()),
        "parse_notes": {k: a["failure"] for k, a in audit.items() if a["failure"]},
        "truncated": sum(a["truncated"] for a in audit.values()),
        "sessions_with_recovery_retry": sum(a["recovery_attempts"] > 1 for a in audit.values()),
    }
    return res, prep


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("systems", nargs="+", help="NAME=details:<glob> | NAME=step0:<val_data_gen jsonl>")
    parser.add_argument("--manifest", help="davidai_test.src.jsonl (reference_segments/words, text)")
    parser.add_argument("--official-inputs", help="official_inputs.json from an earlier run (same references)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--english-normalizer", choices=NORMALIZERS, default="hf_english")
    parser.add_argument("--keep-speaker-limit", action="store_true", help="keep MeetEval's speaker-count guards")
    args = parser.parse_args(argv)
    if bool(args.manifest) == bool(args.official_inputs):
        parser.error("give exactly one of --manifest / --official-inputs")
    require("meeteval", "uv pip install meeteval==0.4.3")
    me.LENIENT = True
    if not args.keep_speaker_limit:
        # Windowed systems exceed MeetEval's guards; results are unchanged otherwise.
        me.lift_meeteval_speaker_guards()
    src = load_manifest(args.manifest, args.official_inputs)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results, prepared = {}, {}
    for spec_arg in args.systems:
        name, spec = spec_arg.split("=", 1)
        res, prep = score_system(name, load_system(spec, sorted(src)), src, args.english_normalizer, args.out_dir)
        res["english_normalizer"] = args.english_normalizer
        results[name], prepared[name] = res, prep
        summary = {k: v for k, v in res.items() if k != "rl_scorer"}
        summary["rl"] = {k: v for k, v in res["rl_scorer"].items() if k != "counts"}
        print(name, json.dumps(summary), flush=True)
    ref_prep = [
        {
            "id": sid,
            "evaluation_duration_s": src[sid]["evaluation_duration_s"],
            "mixed_text": src[sid]["text"],
            "reference_words": src[sid]["reference_words"],
            "reference_segments": src[sid]["reference_segments"],
            "speaker_count_segments": src[sid]["speaker_count_segments"],
        }
        for sid in sorted(src)
    ]
    (args.out_dir / "official_inputs.json").write_text(json.dumps({"reference": ref_prep, "systems": prepared}))
    (args.out_dir / "scores.json").write_text(json.dumps(results, indent=1))
    print("WROTE", args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
