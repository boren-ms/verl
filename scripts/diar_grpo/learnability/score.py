"""Score the window probe with unchanged wvote and the frozen protocol files."""

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

PROTOCOL = Path("/root/data/wvote/score/protocol")
FROZEN = {
    "rescore.py": "0bd9c93297790083fd41009ac991b68916113cf81d9e9b5d0644b13869548ac1",
    "text_metrics.py": "8ffb1232365af7cdf34c2884eaca734b32fd23c59cab115bf08dd202dd318d6f",
}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))


def silent_counts(detail, normalize, duration, meeting_eval):
    """Diagnostic FA and insertions for a window without reference speech.

    The frozen rescore coverage guard requires reference RTTM speech, so this
    zero-denominator case is reported separately from the frozen error rates.
    """
    per_speaker = defaultdict(list)
    for line in meeting_eval.hypothesis_rttm_lines([detail]):
        parts = line.split()
        a = max(0.0, float(parts[3]))
        b = min(duration, float(parts[3]) + float(parts[4]))
        if b > a:
            per_speaker[parts[7]].append((a, b))
    fa = 0.0
    for intervals in per_speaker.values():
        end = 0.0
        for a, b in sorted(intervals):
            fa += max(0.0, b - max(a, end))
            end = max(end, b)
    lexical, _ = meeting_eval.hypothesis_seglst([detail], normalize)
    errors = sum(len(segment["words"].split()) for segment in lexical)
    return (
        {"scored_speaker_time": 0.0, "missed_speaker_time": 0.0, "falarm_speaker_time": fa, "speaker_error_time": 0.0},
        {"length": 0, "cp_errors": errors, "plain_errors": errors},
    )


def score(args):
    for name, sha in FROZEN.items():
        assert hashlib.sha256((PROTOCOL / name).read_bytes()).hexdigest() == sha
    sys.path.insert(0, str(PROTOCOL))
    import rescore
    import text_metrics
    from vibevoice_asr import meeting_eval
    from vibevoice_asr.moss.format import parse_moss, to_vibevoice_json
    from vibevoice_asr.moss.rl_score import reference_items
    from vibevoice_asr.moss.rl_traj import window_validity
    from vibevoice_asr.moss.rl_vote import field_configs, reward_config, vote_reward, window_accuracies

    rows = {r["id"]: r for r in map(json.loads, (args.out / "selected.jsonl").read_text().splitlines())}
    raw = [json.loads(x) for x in (args.out / f"raw-{args.shard}.jsonl").read_text().splitlines()]
    by_id = defaultdict(list)
    for result in raw:
        by_id[result["id"]].append(result)
    config = reward_config(None)
    grouped = defaultdict(list)
    for identifier, results in by_id.items():
        row = rows[identifier]
        assert len(results) == 33 and len({(r["temperature"], r["candidate"]) for r in results}) == 33
        baseline = None
        for result in sorted(results, key=lambda r: (r["temperature"], r["candidate"])):
            valid, why = window_validity(
                result["raw"], truncated=result["finish_reason"] == "length", input_s=row["audio_length"]
            )
            segments = parse_moss(result["raw"])
            acc = window_accuracies(row, 0, row["audio_length"], segments, valid=valid, config=config)
            if result["temperature"] == 0:
                baseline = acc
            reward = vote_reward(acc, baseline if result["temperature"] else None, fields=field_configs(None))
            result = {
                **result,
                "valid": valid,
                "invalid_reason": why,
                "score": reward["score"],
                "acc": {k: v if math.isfinite(v) else None for k, v in acc.items()},
                "segments": segments,
            }
            grouped[row["source"]].append(result)

    final = []
    for source, results in grouped.items():
        directory = args.out / f"score-{args.shard}" / source
        directory.mkdir(parents=True, exist_ok=True)
        language = "en" if source == "ami_train" else "zh"
        norm = meeting_eval.QwenNormalizer(
            "/root/data/wvote/score/bundle/pinniped-bundle/vvrepro/qwen2_audio_eval", language, language == "zh"
        )
        ref_norm, hyp_norm, details = [], [], []
        ref_rttm, uem, ids = [], [], []
        silent = {}
        for index, result in enumerate(results):
            row = rows[result["id"]]
            sid = f"probe{args.shard:02d}_{index:04d}"
            result["score_id"] = sid
            reference, words = reference_items(row["segments"], source=source, config=config)
            detail = {"id": sid, "raw_response": to_vibevoice_json(result["segments"])}
            if not reference:
                silent[sid] = silent_counts(detail, norm, row["audio_length"], meeting_eval)
                continue
            ids.append(sid)
            ref_rttm.extend(
                f"SPEAKER {sid} 1 {a:.6f} {b - a:.6f} <NA> <NA> {s} <NA> <NA>\n" for a, b, s in reference if b > a
            )
            uem.append(f"{sid} 1 0 {row['audio_length']:.6f}\n")
            ref_norm.extend(
                meeting_eval.normalize_reference(
                    [
                        {"session_id": sid, "speaker": s, "start_time": a, "end_time": b, "words": text}
                        for a, b, s, text in words
                    ],
                    norm,
                )
            )
            details.append(detail)
        hyp_norm, _ = meeting_eval.hypothesis_seglst(details, norm)
        for name, value in (
            ("reference.normalized.seglst.json", ref_norm),
            ("hypothesis.normalized.seglst.json", hyp_norm),
        ):
            write_json(directory / name, value)
        (directory / "reference.rttm").write_text("".join(ref_rttm))
        (directory / "hypothesis.rttm").write_text("".join(meeting_eval.hypothesis_rttm_lines(details)))
        (directory / "reference.uem").write_text("".join(uem))
        meeting_eval.DER_SETTINGS = rescore.SETTINGS
        cached_der = meeting_eval.score_der(
            directory / "reference.rttm", directory / "hypothesis.rttm", directory / "reference.uem", ids
        )
        cp = rescore.cpwer_from_normalized(directory)
        cp_rate = sum(r["errors"] for r in cp.values()) / sum(r["length"] for r in cp.values())
        write_json(
            directory / "scores.json", {"der": cached_der, "metrics": {"cpwer": {"aggregate": {"error_rate": cp_rate}}}}
        )
        rescore.EXPECTED[source] = len(ids)  # Metadata coverage for new training-window inputs.
        rescore.ROOT = directory
        record = {
            "model": "seed600-window",
            "repeat": f"shard{args.shard}",
            "dataset": source,
            "score_id": source,
            "layout": "meeting",
            "score_dir": str(directory),
            "reference_rttm": str(directory / "reference.rttm"),
            "hypothesis_rttm": str(directory / "hypothesis.rttm"),
            "uem": str(directory / "reference.uem"),
        }
        frozen = rescore.score(record)
        text_record = {**record, "dataset": "ami-ihm" if language == "en" else "aishell4-test"}
        lexical = text_metrics.six_text(text_record, frozen["cpwer_counts"], {})
        counts = frozen["settings"]["collar0_all"]["per_session"]
        for result in results:
            sid = result["score_id"]
            row = rows[result["id"]]
            der, text = (None, None) if sid in silent else (counts[sid], lexical["per_session"][sid])
            final.append(
                {k: v for k, v in result.items() if k not in ("segments", "raw")}
                | {
                    "source": source,
                    "session": row["session"],
                    "der": der,
                    "text": text,
                    "empty_reference": sid in silent,
                    "empty_reference_diagnostics": silent.get(sid),
                }
            )
        print(f"FROZEN_SCORED {args.shard} {source} {len(results)}", flush=True)
    write_json(args.out / f"scored-{args.shard}.json", final)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard", type=int, required=True)
    score(p.parse_args())
