"""在空闲 CPU 上只读 M0 r1，生成绑定输入身份的停顿诊断。"""

import argparse
import collections
import importlib.metadata
import json
import math
import os
import resource
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from core import FA_DEFINITION, fa_breakdown
from identity import canonical_digest, file_digest, group_identity
from pause_core import (
    FRAME_SECONDS,
    PAUSE_DEFINITION,
    acoustic_features,
    boundary_features,
    candidate_gaps,
    duration_bin,
    energy_references,
    fa_intervals,
    reference_activity,
    silence_oracle,
)
from run import dais_groups, david_groups, dump, imported_e0, jsonl, load, official_counts, protocol_counts, transform


def pst_now():
    return datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S PST")


def source_identity(root):
    directory = Path(__file__).parent
    sources = {
        name: file_digest(directory / name)
        for name in ("core.py", "run.py", "identity.py", "pause_core.py", "pause_diagnosis.py", "PAUSE_PROTOCOL.md")
    }
    sources["runtime/postproc.py"] = file_digest(root / "runtime/postproc.py")
    for source_root in (root / "runtime/src", root / "runtime/plugins"):
        for path in sorted(source_root.rglob("*.py")):
            sources[str(path.relative_to(root))] = file_digest(path)
    return sources


def load_vad():
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        import silero_vad
        from silero_vad import load_silero_vad

        if importlib.metadata.version("silero-vad") != "6.2.0":
            raise ValueError("Requires official silero-vad==6.2.0")
        model = load_silero_vad().to("cpu").eval()
        weights = {path.name: file_digest(path) for path in sorted(Path(silero_vad.__file__).parent.rglob("*.jit"))}
        if not weights:
            raise ValueError("Missing packaged JIT weight identity")
        return model, dict(mode="silero", version="6.2.0", license="MIT", weights=weights)
    except (ImportError, OSError, RuntimeError) as error:
        return None, dict(mode="energy-only", failure_type=type(error).__name__)


def frame_features(path, model):
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly

    waveform, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    waveform = waveform.mean(axis=1)
    if sample_rate != 16000:
        divisor = math.gcd(sample_rate, 16000)
        waveform = resample_poly(waveform, 16000 // divisor, sample_rate // divisor).astype(np.float32)
    if not len(waveform) or not np.isfinite(waveform).all():
        raise ValueError("Empty or nonfinite audio")
    audio_duration = len(waveform) / 16000
    valid_lengths = np.minimum(512, len(waveform) - np.arange(0, len(waveform), 512))
    frames = np.pad(waveform, (0, (-len(waveform)) % 512)).reshape(-1, 512)
    energy = 20 * np.log10(np.sqrt(np.square(frames, dtype=np.float64).sum(axis=1) / valid_lengths) + 1e-10)
    probabilities = None
    if model is not None:
        model.reset_states()
        probabilities = np.empty(len(frames), dtype=np.float32)
        with torch.inference_mode():
            for index, frame in enumerate(frames):
                probabilities[index] = float(model(torch.from_numpy(frame), 16000).item())
    return energy, probabilities, audio_duration


def reference_words(metadata):
    words = []
    for word in metadata.get("reference_words", []):
        start = word.get("start_s", word.get("start"))
        end = word.get("end_s", word.get("end"))
        if start is None and end is None:
            continue
        if start is None or end is None or not math.isfinite(float(start) + float(end)) or end < start:
            raise ValueError("Invalid reference word boundary")
        words.append(dict(start=float(start), end=float(end), text=word.get("text", "")))
    return sorted(words, key=lambda word: (word["start"], word["end"]))


def intersection_duration(start, end, intervals):
    return sum(max(0, min(end, right) - max(start, left)) for left, right in intervals)


def uvad_activity(session, e0):
    activity, _ = transform(session, "U-VAD", e0, None, None)
    return activity


def diagnose_session(session, model, e0, words=None):
    energy, probabilities, audio_duration = frame_features(session["audio"], model)
    if audio_duration + 0.002 < session["duration"]:
        raise ValueError("Audio is shorter than evaluation region")
    noise, speech = energy_references(energy, session["reference"], session["duration"], audio_duration)
    words = reference_words(session["metadata"]) if words is None else words
    intervals, other = fa_intervals(session["reference"], session["hypothesis"], session["duration"])

    def features(start, end):
        return acoustic_features(start, end, energy, probabilities, noise, speech, audio_duration)

    for interval in intervals:
        interval.update(features(interval["start"], interval["end"]))
        interval.update(boundary_features(interval["start"], interval["end"], words))
        interval["duration_bin"] = duration_bin(interval["duration_s"])
    gaps = []
    for start, end in candidate_gaps(session["reference"], session["duration"]):
        crossing = [
            segment
            for segment in session["hypothesis"]
            if segment["start"] <= start + 1e-9 and segment["end"] >= end - 1e-9
        ]
        if crossing:
            gaps.append(
                dict(
                    start=start,
                    end=end,
                    speakers=sorted({item["speaker"] for item in crossing}),
                    **features(start, end),
                )
            )
    transformed = silence_oracle(session["hypothesis"], gaps)
    vad_activity = uvad_activity(session, e0)
    vad_breakdown = fa_breakdown(session["reference"], vad_activity, session["duration"])
    vad_by_speaker = {
        speaker: reference_activity([item for item in vad_activity if item["speaker"] == speaker], session["duration"])
        for speaker in {item["speaker"] for item in session["hypothesis"]}
    }
    missed = collections.Counter()
    for gap in gaps:
        width = gap["end"] - gap["start"]
        for speaker in gap["speakers"]:
            remaining = intersection_duration(gap["start"], gap["end"], vad_by_speaker[speaker])
            missed["candidate_s"] += width
            missed["candidate_count"] += 1
            missed["remaining_s"] += remaining
            missed[f"{gap['label']}_remaining_s"] += remaining
            if remaining >= width - 1e-7:
                missed["uncut_s"] += width
                missed["uncut_count"] += 1
                missed[f"{gap['label']}_uncut_s"] += width
    breakdown = fa_breakdown(session["reference"], session["hypothesis"], session["duration"])
    for category in ("interior", "edge"):
        if (
            abs(sum(item["duration_s"] for item in intervals if item["category"] == category) - breakdown[category])
            > 1e-6
        ):
            raise ValueError("FA interval decomposition differs from hypothesis-boundaries-v1")
    if abs(other - breakdown["other"]) > 1e-6:
        raise ValueError("Other FA differs from original definition")
    return dict(
        id=session["id"],
        duration_s=session["duration"],
        audio_duration_s=audio_duration,
        noise_floor_dbfs=noise,
        speech_median_dbfs=speech,
        word_boundary_available=bool(words),
        intervals=intervals,
        gaps=gaps,
        other_FA_s=other,
        FA_breakdown=breakdown,
        U_VAD_missed=dict(missed),
        U_VAD_counts=dict(
            reference=vad_breakdown["reference"],
            miss=vad_breakdown["miss"],
            FA=sum(vad_breakdown[key] for key in ("interior", "edge", "other")),
        ),
        oracle_activity=transformed,
        transcript_sha256=canonical_digest(session["transcript"]),
    ), (energy, probabilities)


def verify_counts(actual, expected):
    for term in ("reference", "miss", "FA", "conf"):
        if abs(actual[term] - expected[term]) > 0.002:
            raise ValueError(f"M0 r1 reproduction failed: {term}: {actual[term]} != {expected[term]}")


def selected_groups(root):
    yield from dais_groups(root, models=("M0",), repeats=("r1",))
    yield next(david_groups(root))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--code-head", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--benchmark-dataset", choices=("DAIS-2", "DavidAI"))
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.benchmark_dataset and not args.limit:
        raise ValueError("Dataset selection is only allowed for a bounded benchmark")
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("Invalid shard")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.getpriority(os.PRIO_PROCESS, 0) != 19:
        raise ValueError("Requires CUDA_VISIBLE_DEVICES='' and nice 19")
    started = time.monotonic()
    root = args.root.resolve()
    sys.path[:0] = [str(root / "runtime/src"), str(root / "runtime/plugins/vibevoice_asr/src")]
    manifest = load(root / "frozen/input-manifest.json")
    model, vad_identity = load_vad()
    runtime = dict(
        definition=PAUSE_DEFINITION,
        FA_definition=FA_DEFINITION,
        sources=source_identity(root),
        code_head=args.code_head,
        vad=vad_identity,
        packages={
            name: importlib.metadata.version(name)
            for name in ("torch", "torchaudio", "numpy", "scipy", "soundfile", "meeteval")
        },
        md_eval_sha256=file_digest(
            Path(importlib.metadata.distribution("meeteval").locate_file("meeteval/der/md-eval-22.pl"))
        ),
    )
    runtime_fingerprint = canonical_digest(runtime)
    frozen_runtime = load(root / "frozen/runtime-identity.json")
    if runtime["md_eval_sha256"] != frozen_runtime["md_eval_sha256"]:
        raise ValueError("md-eval-22 differs from frozen stage-0 scorer")
    destination = root / (("benchmark-" + (args.benchmark_dataset or "first")) if args.limit else "diagnosis")
    destination.mkdir(exist_ok=True)
    dump(destination / f"runtime-{args.shard_index}.json", dict(runtime, fingerprint=runtime_fingerprint))
    e0 = imported_e0(root)
    session_index = 0
    processed = 0
    try:
        for group in selected_groups(root):
            if args.benchmark_dataset and group["dataset"] != args.benchmark_dataset:
                continue
            group["run_fingerprint"] = manifest["run_fingerprint"]
            group_key = "/".join(group[name] for name in ("dataset", "model", "repeat", "language"))
            input_fingerprint = group_identity(group)
            if input_fingerprint != manifest["expected_input_fingerprints"][group_key]:
                raise ValueError(f"Stage-0 input identity mismatch: {group_key}")
            frozen = root / "frozen/output" / group_key / "A/summary.json"
            original = load(frozen)
            expected = {record["id"]: record for record in original["records"]}
            uvad_frozen = frozen.parent.parent / "U-VAD/summary.json"
            uvad_original = load(uvad_frozen)
            uvad_expected = {record["id"]: record for record in uvad_original["records"]}
            if uvad_original["input_fingerprint"] != input_fingerprint or set(uvad_expected) != set(expected):
                raise ValueError("Stage-0 U-VAD coverage or identity mismatch")
            if set(expected) != {session["id"] for session in group["sessions"]}:
                raise ValueError("Stage-0 coverage mismatch")
            if original["input_fingerprint"] != input_fingerprint:
                raise ValueError("Stage-0 baseline identity mismatch")
            word_path = root / "dais/prepared/references" / group["language"] / "speaker_words.jsonl"
            word_identity = file_digest(word_path) if group["dataset"] == "DAIS-2" else None
            words_by_id = (
                {
                    row["id"]: reference_words(
                        dict(
                            reference_words=[
                                dict(start=word["start_time"], end=word["end_time"], text=word["words"])
                                for word in row["words"]
                            ]
                        )
                    )
                    for row in jsonl(word_path)
                }
                if word_identity
                else None
            )
            if words_by_id is not None and set(words_by_id) != set(expected):
                raise ValueError("Reference word sidecar coverage mismatch")
            selected = []
            summaries = []
            activities = []
            for session in group["sessions"]:
                assigned = session_index % args.shard_count == args.shard_index
                session_index += 1
                if not assigned:
                    continue
                output = destination / group["dataset"] / group["language"] / f"{session['id']}.json"
                signature = canonical_digest(
                    [
                        runtime_fingerprint,
                        input_fingerprint,
                        session["id"],
                        file_digest(frozen),
                        file_digest(uvad_frozen),
                        word_identity,
                    ]
                )
                if output.exists():
                    summary = load(output)
                    if summary.get("signature") != signature:
                        raise ValueError("Cached diagnosis identity mismatch; use a clean output directory")
                else:
                    session_started = time.monotonic()
                    cpu_started = time.process_time()
                    words = words_by_id[session["id"]] if words_by_id is not None else None
                    summary, frames = diagnose_session(session, model, e0, words)
                    summary.update(
                        dataset=group["dataset"],
                        language=group["language"],
                        signature=signature,
                        definition=PAUSE_DEFINITION,
                        FA_definition=FA_DEFINITION,
                        input_fingerprint=input_fingerprint,
                        baseline_summary_sha256=file_digest(frozen),
                        runtime_fingerprint=runtime_fingerprint,
                        reference_words_sha256=word_identity,
                        U_VAD_summary_sha256=file_digest(uvad_frozen),
                        A={term: expected[session["id"]][term] for term in ("reference", "miss", "FA", "conf")},
                    )
                    measured_FA = sum(item["duration_s"] for item in summary["intervals"]) + summary["other_FA_s"]
                    if abs(measured_FA - summary["A"]["FA"]) > 0.002:
                        raise ValueError("Extracted FA does not reproduce original scorer")
                    output.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(
                        output.parent / f"{session['id']}.frames.npz",
                        energy=frames[0],
                        probabilities=np.array([]) if frames[1] is None else frames[1],
                        frame_s=FRAME_SECONDS,
                    )
                    summary["acoustic_cpu_s"] = time.process_time() - cpu_started
                    summary["acoustic_wall_s"] = time.monotonic() - session_started
                    for term, actual in summary["U_VAD_counts"].items():
                        if abs(actual - uvad_expected[session["id"]][term]) > 0.002:
                            raise ValueError(f"U-VAD reproduction failed: {term}")
                    summary["U_VAD_counts_reproduced"] = True
                    dump(output, summary)
                selected.append(session)
                summaries.append(summary)
                activities.append(summary["oracle_activity"])
                processed += 1
                print(
                    json.dumps(
                        dict(
                            time_pst=pst_now(),
                            processed=processed,
                            dataset=group["dataset"],
                            language=group["language"],
                            id=session["id"],
                            cpu_s=summary["acoustic_cpu_s"],
                        )
                    ),
                    flush=True,
                )
                if args.limit and processed >= args.limit:
                    break
            if selected:
                scoring_group = dict(group, sessions=selected)
                scoring_dir = destination / "scoring" / group["dataset"] / group["language"] / str(args.shard_index)
                scoring_dir.mkdir(parents=True, exist_ok=True)
                if group["dataset"] == "DAIS-2":
                    baseline_scores = {
                        session["id"]: official_counts(session, session["hypothesis"]) for session in selected
                    }
                    oracle_scores = {
                        session["id"]: official_counts(session, activity)
                        for session, activity in zip(selected, activities, strict=True)
                    }
                else:
                    baseline_dir = scoring_dir / "A"
                    baseline_dir.mkdir(exist_ok=True)
                    baseline_scores = protocol_counts(
                        scoring_group, [session["hypothesis"] for session in selected], baseline_dir
                    )
                    oracle_scores = protocol_counts(scoring_group, activities, scoring_dir)
                for session, summary in zip(selected, summaries, strict=True):
                    verify_counts(baseline_scores[session["id"]], summary["A"])
                    summary["A_recomputed"] = baseline_scores[session["id"]]
                    summary["B"] = oracle_scores[session["id"]]
                    summary["baseline_reproduced"] = True
                    summary["finished_pst"] = pst_now()
                    if canonical_digest(session["transcript"]) != summary["transcript_sha256"]:
                        raise ValueError("Transcript changed")
                    if abs(summary["A"]["miss"] - summary["B"]["miss"]) > 0.002:
                        raise ValueError("Silence-only oracle unexpectedly changes miss")
                    dump(destination / group["dataset"] / group["language"] / f"{session['id']}.json", summary)
            if args.limit and processed >= args.limit:
                break
    finally:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        dump(
            destination / f"resources-{args.shard_index}.json",
            dict(
                time_pst=pst_now(),
                code_head=args.code_head,
                processed=processed,
                elapsed_s=time.monotonic() - started,
                cpu_s=usage.ru_utime + usage.ru_stime,
                child_cpu_s=children.ru_utime + children.ru_stime,
                max_rss_kib=usage.ru_maxrss,
            ),
        )


if __name__ == "__main__":
    main()
