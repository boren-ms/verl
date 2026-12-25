"""Read existing outputs and evaluate timing-only upper bounds on idle CPUs."""

import argparse
import collections
import hashlib
import importlib.util
import json
import math
import os
import resource
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from core import (
    FA_DEFINITION,
    checked_pieces,
    fa_breakdown,
    normalized_uroman,
    oracle_pieces,
    rates,
    reference_statistics,
    uroman_coverage,
)
from identity import canonical_digest, group_identity, runtime_identity, text_identity


def load(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_rttm(path):
    result = collections.defaultdict(list)
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        fields = line.split()
        start = float(fields[3])
        result[fields[1]].append(dict(start=start, end=start + float(fields[4]), speaker=fields[7]))
    return dict(result)


def attach_text(activity, transcript):
    remaining = list(transcript)
    for segment in activity:
        candidates = [
            item
            for item in remaining
            if item["speaker"] == segment["speaker"]
            and abs(item["start"] - segment["start"]) < 0.0011
            and abs(item["end"] - segment["end"]) < 0.0011
        ]
        if not candidates:
            raise ValueError(f"Timing/transcript association missing: {segment}")
        segment["text"] = candidates[0]["text"]
        remaining.remove(candidates[0])
    return activity


def standard_segment(item):
    return dict(
        start=float(item["start_s"]), end=float(item["end_s"]), speaker=str(item["speaker"]), text=item.get("text", "")
    )


def dais_groups(root, models=("M0", "PX"), repeats=("r1", "r2")):
    from vibevoice_asr import meeting_eval

    meeting_eval.LENIENT = True
    for model in models:
        for repeat in repeats:
            for directory in sorted((root / "dais/scores" / model / repeat).iterdir()):
                if not directory.is_dir() or not (directory / "official.raw.json").exists():
                    continue
                language = directory.name
                reference_root = root / "dais/prepared/references" / language
                metadata = {item["id"]: item for item in jsonl(reference_root / "official.jsonl")}
                references = read_rttm(reference_root / "reference.rttm")
                hypotheses = read_rttm(directory / "hypothesis.rttm")
                raw = {item["id"]: item for item in jsonl(directory / "details.jsonl")}
                sidecars = {item["id"]: item for item in jsonl(directory / "hypothesis.jsonl")}
                cached = {item["id"]: item for item in load(directory / "official.raw.json")["records"]}
                if set(metadata) != set(raw) or set(metadata) != set(cached) or set(metadata) != set(sidecars):
                    raise ValueError("DAIS-2 session coverage mismatch")
                sessions = []
                for session_id, meta in sorted(metadata.items()):
                    parsed, _ = meeting_eval.parse_row(raw[session_id])
                    parsed = [
                        dict(
                            start=float(item["start_s"]),
                            end=float(item["end_s"]),
                            speaker=str(item["speaker"]),
                            text=item["text"],
                        )
                        for item in parsed
                        if item["speaker"] is not None
                        and item["text"].strip().lower() not in meeting_eval.DER_SPEECH_EXCLUDED
                        and math.isfinite(item["start_s"] + item["end_s"])
                        and 0 <= item["start_s"] < item["end_s"]
                    ]
                    original = [standard_segment(item) for item in meta["speaker_count_segments"]]
                    sessions.append(
                        dict(
                            id=session_id,
                            duration=float(meta["duration_s"]),
                            reference=references.get(session_id, []),
                            original_reference=original,
                            hypothesis=attach_text(hypotheses.get(session_id, []), parsed),
                            transcript=sidecars[session_id],
                            metadata=meta,
                            cached=cached[session_id],
                            audio=str(root / "dais/prepared/audio" / f"{session_id}.wav"),
                        )
                    )
                yield dict(
                    dataset="DAIS-2",
                    model=model,
                    repeat=repeat,
                    language=language,
                    sessions=sessions,
                    source=str(directory),
                )


def david_groups(root):
    locations = [
        (model, repeat, root / "david/scores" / model / repeat) for model in ("M0",) for repeat in ("r1", "r2")
    ]
    locations += [("PX", repeat, root / "runtime" / f"rr-px-{repeat}-thr0.4/davidai-test") for repeat in ("r1", "r2")]
    locations += [("M0-HF", "r1", root / "runtime/orig-m0/davidai-test")]
    for model, repeat, directory in locations:
        directory = directory / "davidai" if (directory / "davidai").is_dir() else directory
        prepared = load(directory / "official_inputs.json")
        if len(prepared["systems"]) != 1:
            raise ValueError("Ambiguous DavidAI system")
        score_id = next(iter(prepared["systems"]))
        transcript = {item["id"]: item for item in prepared["systems"][score_id]}
        reference = read_rttm(directory / f"{score_id}.ref.rttm")
        hypothesis = read_rttm(directory / f"{score_id}.hyp.rttm")
        cached = load(directory / "scores.json")[score_id]
        sessions = []
        for meta in prepared["reference"]:
            session_id = meta["id"]
            parsed = [standard_segment(item) for item in transcript[session_id]["segments"]]
            original = [
                standard_segment(item) for item in meta.get("speaker_count_segments", meta["reference_segments"])
            ]
            sessions.append(
                dict(
                    id=session_id,
                    duration=float(meta["evaluation_duration_s"]),
                    reference=reference.get(session_id, []),
                    original_reference=original,
                    hypothesis=attach_text(hypothesis.get(session_id, []), parsed),
                    transcript=transcript[session_id],
                    metadata=meta,
                    audio=str(root / "runtime/davidai-test" / f"{session_id}.wav"),
                )
            )
        if len(sessions) != 45 or set(transcript) != {item["id"] for item in sessions}:
            raise ValueError("DavidAI requires all 45 sessions")
        yield dict(
            dataset="DavidAI",
            model=model,
            repeat=repeat,
            language="en",
            sessions=sessions,
            source=str(directory),
            cached=cached,
        )


def official_counts(session, activity):
    from dai_asr_i18n.scoring.diarization import DiarizationSegment, diarization_error_rate

    reference = [DiarizationSegment(item["speaker"], item["start"], item["end"]) for item in session["reference"]]
    hypothesis = [DiarizationSegment(item["speaker"], item["start"], item["end"]) for item in activity]
    score = diarization_error_rate(reference, hypothesis, collar_s=0, evaluation_duration_s=session["duration"])
    return dict(
        reference=score.reference_speaker_time_s, miss=score.missed_s, FA=score.false_alarm_s, conf=score.confusion_s
    )


def text_scores(group, root):
    destination = (
        root / "text-cache" / group["dataset"] / group["model"] / group["repeat"] / f"{group['language']}.json"
    )
    transcript_hash = digest([session["transcript"] for session in group["sessions"]])
    text_fingerprint = text_identity(group)
    if destination.exists():
        cached = load(destination)
        if cached.get("text_fingerprint") == text_fingerprint:
            if any(value is None for value in cached["records"].values()):
                raise ValueError("Cached official cp coverage is incomplete")
            return cached["records"]
    records = {}
    if group["dataset"] == "DAIS-2":
        from dai_asr_i18n.evaluation.hypotheses import hypothesis_text_by_speaker
        from dai_asr_i18n.evaluation.model_text import clean_model_segments
        from dai_asr_i18n.scoring import score_speakers

        language = group["language"]
        metric = "cer" if language in {"zh", "ja", "ko", "th"} else "ser" if language == "vi" else "wer"
        for session in group["sessions"]:
            expected = session["cached"]["metrics"].get("cp" + metric)
            nonempty_speakers = sum(bool(text) for text in session["metadata"]["text_by_speaker"].values())
            unavailable = session["cached"].get("unavailable", {}).get("cp_text")
            official_included = nonempty_speakers >= 2
            if expected is None and (
                official_included
                or unavailable != "official score_sample omits cp text for fewer than two nonempty reference speakers"
            ):
                raise ValueError(f"Missing mandatory official cp for {session['id']}")
            if expected is not None and not official_included:
                raise ValueError("Official cp eligibility does not reproduce toolkit policy")
            sidecar = session["transcript"]
            segments = sidecar.get("text_segments")
            if segments is None:
                segments = [
                    dict(speaker=speaker, text=text) for speaker, text in sidecar.get("text_by_speaker", {}).items()
                ]
            blob = {
                "verbatim": {
                    "segments": [dict(speaker_external_id=item["speaker"], text=item["text"]) for item in segments]
                }
            }
            hypothesis = hypothesis_text_by_speaker(clean_model_segments(blob, language))
            actual = score_speakers(
                session["metadata"]["text_by_speaker"], hypothesis, language=language, metric=metric
            ).to_dict()
            if expected is not None and (
                actual["numerator"] != expected["numerator"] or actual["denominator"] != expected["denominator"]
            ):
                raise ValueError("Official cp does not reproduce original baseline")
            records[session["id"]] = dict(
                metric="cp" + metric,
                numerator=actual["numerator"],
                denominator=actual["denominator"],
                input_sha256=digest([actual["reference_normalized"], actual["hypothesis_normalized"]]),
                official_included=official_included,
                official_unavailable=unavailable if not official_included else None,
            )
    else:
        import meeteval
        from meeteval.wer import cpwer
        from vibevoice_asr.meeting_eval import lift_meeteval_speaker_guards

        sys.path.insert(0, str(root / "runtime/plugins/phimm/src/recipe/phimm/utils"))
        from open_asr_normalizer.hf_english_normalizer import _HFEnglishTextNormalizer

        normalize = _HFEnglishTextNormalizer()
        lift_meeteval_speaker_guards()
        for session in group["sessions"]:
            reference = collections.defaultdict(list)
            for word in session["metadata"]["reference_words"]:
                reference[str(word["speaker"])].extend(normalize(word["text"].strip()).split())
            reference = [
                dict(session_id=session["id"], speaker=speaker, words=" ".join(words))
                for speaker, words in reference.items()
            ]
            hypothesis = [
                dict(session_id=session["id"], speaker=str(item["speaker"]), words=normalize(item["text"].strip()))
                for item in session["transcript"]["segments"]
            ]
            if not hypothesis:
                hypothesis = [dict(session_id=session["id"], speaker="<empty>", words="")]
            actual = cpwer(meeteval.io.SegLST(reference), meeteval.io.SegLST(hypothesis))[session["id"]]
            records[session["id"]] = dict(
                metric="cpwer",
                numerator=int(actual.errors),
                denominator=int(actual.length),
                input_sha256=digest([reference, hypothesis]),
            )
        actual_rate = (
            100
            * sum(item["numerator"] for item in records.values())
            / sum(item["denominator"] for item in records.values())
        )
        if abs(actual_rate - group["cached"]["meeteval_wer"]["cpwer"]) > 0.00051:
            raise ValueError("DavidAI cpWER does not reproduce original baseline")
    dump(
        destination, dict(source_transcript_sha256=transcript_hash, text_fingerprint=text_fingerprint, records=records)
    )
    return records


def protocol_counts(group, activities, directory):
    import meeteval.der

    reference_lines, hypothesis_lines, uem_lines = [], [], []
    for session, activity in zip(group["sessions"], activities, strict=True):
        session_id = session["id"]
        uem_lines.append(f"{session_id} 1 0 {session['duration']:.9f}")
        for segments, output in ((session["reference"], reference_lines), (activity, hypothesis_lines)):
            for item in segments:
                output.append(
                    f"SPEAKER {session_id} 1 {item['start']:.9f} {item['end'] - item['start']:.9f}"
                    f" <NA> <NA> {item['speaker']} <NA> <NA>"
                )
    paths = [directory / name for name in ("reference.rttm", "hypothesis.rttm", "reference.uem")]
    for path, lines in zip(paths, (reference_lines, hypothesis_lines, uem_lines), strict=True):
        path.write_text("\n".join(lines) + "\n")
    scores = meeteval.der.md_eval_22(paths[0], paths[1], collar=0, regions="all", uem=paths[2])
    if set(scores) != {item["id"] for item in group["sessions"]}:
        raise ValueError("md-eval did not cover every session")
    return {
        session_id: dict(
            reference=float(score.scored_speaker_time),
            miss=float(score.missed_speaker_time),
            FA=float(score.falarm_speaker_time),
            conf=float(score.speaker_error_time),
        )
        for session_id, score in scores.items()
    }


def imported_e0(root):
    specification = importlib.util.spec_from_file_location("e0_postproc", root / "runtime/postproc.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def transform(session, variant, e0, aligner, romanizer):
    original_digest = digest(session["transcript"])
    activity, attempts, successes = [], 0, 0
    audio = e0.Audio(session["audio"]) if variant not in ("A", "U-oracle") else None
    threshold = e0.vad_threshold(audio.energy_db(), 0.3) if variant == "U-VAD" and session["hypothesis"] else None
    fallback = collections.Counter()
    aligned_audio_seconds = 0.0
    for segment in session["hypothesis"]:
        if variant == "A":
            pieces = [(segment["start"], segment["end"])]
        elif variant == "U-oracle":
            pieces = oracle_pieces(segment["start"], segment["end"], session["reference"])
        elif variant == "U-VAD":
            pieces = e0.vad_pieces(audio, segment["start"], segment["end"], 0.2, threshold)
        else:
            attempts += 1
            text = segment["text"]
            if variant == "U-align-E0":
                units = e0.text_units(text, "en")
            else:
                normalized = normalized_uroman(text, romanizer)
                units = e0.text_units(normalized, "en")
                coverage = uroman_coverage(text, romanizer)
                if coverage["covered_letters"] != coverage["letters"]:
                    units = []
                    fallback["uroman_incomplete_letter_coverage"] += 1
            try:
                times = aligner.align(audio, segment["start"], segment["end"], units) if units else None
                if (
                    not times
                    or len(times) != len(units)
                    or any(not math.isfinite(start + end) or end <= start for start, end in times)
                ):
                    fallback["alignment_failed_or_uncovered"] += 1
                    pieces = None
                else:
                    pieces, _ = e0.fa_pieces(times, units, 0.2, segment["start"], segment["end"])
                    pieces = e0.pad_pieces(pieces, 0.2, segment["start"], segment["end"])
                    if not pieces:
                        raise ValueError("Alignment produced no activity")
                    checked_pieces(segment, pieces)
                    successes += 1
                    aligned_audio_seconds += segment["end"] - segment["start"]
            except (RuntimeError, ValueError, IndexError) as error:
                fallback[type(error).__name__] += 1
                pieces = None
        if not pieces and variant != "U-oracle":
            pieces = [(segment["start"], segment["end"])]
            if variant == "U-VAD":
                fallback["no_activity_keep_original"] += 1
        activity.extend(checked_pieces(segment, pieces))
    if digest(session["transcript"]) != original_digest:
        raise ValueError("Transcript changed during timing transformation")
    return activity, dict(
        attempts=attempts,
        successes=successes,
        fallback=dict(fallback),
        aligned_audio_seconds=aligned_audio_seconds,
        attempted_audio_seconds=sum(item["end"] - item["start"] for item in session["hypothesis"]) if attempts else 0,
        transcript_sha256=original_digest,
    )


def run_group(group, variant, root, e0, aligner, romanizer):
    destination = root / "output" / group["dataset"] / group["model"] / group["repeat"] / group["language"] / variant
    input_fingerprint = group_identity(group)
    result_fingerprint = canonical_digest([input_fingerprint, variant])
    if (destination / "summary.json").exists():
        previous = load(destination / "summary.json")
        if previous.get("result_fingerprint") == result_fingerprint:
            return
    destination.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    before = resource.getrusage(resource.RUSAGE_SELF)
    children_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    text_counts = text_scores(group, root)
    if variant.startswith("U-align"):
        cache_path = aligner.granularity_cache_root / f"{input_fingerprint}.jsonl"
        if aligner.cache_path != cache_path:
            aligner.cache_path, aligner.cache = cache_path, {}
            if cache_path.exists():
                for line in cache_path.read_text().splitlines():
                    key, value = json.loads(line)
                    aligner.cache[tuple(key)] = value
    activities, audits = [], []
    for session in group["sessions"]:
        activity, audit = transform(session, variant, e0, aligner, romanizer)
        activities.append(activity)
        audits.append(audit)
    counts = (
        {
            session["id"]: official_counts(session, activity)
            for session, activity in zip(group["sessions"], activities, strict=True)
        }
        if group["dataset"] == "DAIS-2"
        else protocol_counts(group, activities, destination)
    )
    records = []
    for session, activity, audit in zip(group["sessions"], activities, audits, strict=True):
        values = counts[session["id"]]
        if variant == "A" and group["dataset"] == "DAIS-2":
            cached = session["cached"]["metrics"]
            for key, source in (
                ("reference", "der_forced"),
                ("miss", "der_forced_miss"),
                ("FA", "der_forced_fa"),
                ("conf", "der_forced_conf"),
            ):
                expected = cached[source]["denominator" if key == "reference" else "numerator"] / 1000
                if abs(values[key] - expected) > 0.00005:
                    raise ValueError(f"DAIS-2 baseline mismatch for {session['id']}/{key}: {values[key]} != {expected}")
        breakdown = fa_breakdown(session["reference"], activity, session["duration"])
        if abs(sum(breakdown[key] for key in ("interior", "edge", "other")) - values["FA"]) > 0.002:
            raise ValueError("False-alarm decomposition does not reproduce scorer")
        if abs(breakdown["miss"] - values["miss"]) > 0.002:
            raise ValueError("Miss decomposition does not reproduce scorer")
        gaps, lengths = reference_statistics(session["reference"])
        records.append(
            dict(
                id=session["id"],
                **values,
                FA_breakdown=breakdown,
                FA_definition=FA_DEFINITION,
                segments=len(activity),
                segment_seconds=sum(item["end"] - item["start"] for item in activity),
                reference_gaps=gaps,
                reference_lengths=lengths,
                **audit,
                cp=text_counts[session["id"]],
            )
        )
    if variant == "A" and group["dataset"] == "DavidAI":
        totals = {key: sum(record[key] for record in records) for key in ("reference", "miss", "FA", "conf")}
        observed = rates(totals)
        expected = group["cached"]["meeteval_der"]["collar0_all"]
        for key in ("DER", "miss", "FA", "conf"):
            if abs(observed[key] - expected["fa" if key == "FA" else key]) > 0.00051:
                raise ValueError(f"DavidAI baseline mismatch for {key}: {observed[key]}")
    after = resource.getrusage(resource.RUSAGE_SELF)
    children_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    summary = {key: value for key, value in group.items() if key != "sessions"}
    summary.update(
        variant=variant,
        records=records,
        elapsed_s=time.monotonic() - started,
        implementation_version="20261218-v3",
        FA_definition=FA_DEFINITION,
        input_fingerprint=input_fingerprint,
        result_fingerprint=result_fingerprint,
        cpu_s=(after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime),
        children_cpu_s=(
            children_after.ru_utime + children_after.ru_stime - children_before.ru_utime - children_before.ru_stime
        ),
        cp_invariant=True,
        source_transcript_sha256=digest([item["transcript"] for item in group["sessions"]]),
    )
    dump(destination / "summary.json", summary)
    print(
        json.dumps(
            {key: summary[key] for key in ("dataset", "model", "repeat", "language", "variant", "elapsed_s", "cpu_s")}
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--variants", default="A,U-oracle,U-VAD")
    parser.add_argument("--datasets", default="DAIS-2,DavidAI")
    parser.add_argument("--languages")
    parser.add_argument("--models")
    parser.add_argument("--repeats")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--align-cache", type=Path)
    parser.add_argument("--limit-groups", type=int)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        parser.error("Require 0 <= shard-index < shard-count")
    root = args.root.resolve()
    sys.path[:0] = [str(root / "runtime/src"), str(root / "runtime/plugins/vibevoice_asr/src")]
    e0 = imported_e0(root)
    variants = args.variants.split(",")
    aligner, romanizer = None, None
    if any(variant.startswith("U-align") for variant in variants):
        import uroman

        romanizer = uroman.Uroman()
        aligner = e0.Aligner(threads=1, device=args.device, cache=None)
        aligner.granularity_cache_root = args.align_cache or root / "alignment-cache"
        aligner.granularity_cache_root.mkdir(parents=True, exist_ok=True)
    identity = runtime_identity(root)
    run_fingerprint = canonical_digest(identity)
    dump(root / "identities" / f"{run_fingerprint}.json", identity)
    groups = []
    if "DAIS-2" in args.datasets.split(","):
        groups.extend(dais_groups(root))
    if "DavidAI" in args.datasets.split(","):
        groups.extend(david_groups(root))
    if args.languages:
        groups = [group for group in groups if group["language"] in args.languages.split(",")]
    if args.models:
        groups = [group for group in groups if group["model"] in args.models.split(",")]
    if args.repeats:
        groups = [group for group in groups if group["repeat"] in args.repeats.split(",")]
    groups = groups[args.shard_index :: args.shard_count]
    for group_index, group in enumerate(groups):
        if args.limit_groups is not None and group_index >= args.limit_groups:
            break
        group["run_fingerprint"] = run_fingerprint
        for variant in variants:
            if variant == "U-align-E0" and group["language"] != "en":
                continue
            run_group(group, variant, root, e0, aligner, romanizer)


if __name__ == "__main__":
    process_started = time.monotonic()
    try:
        main()
    finally:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        root = Path(sys.argv[1]).resolve()
        if root.is_dir():
            with (root / "resource-journal.jsonl").open("a") as handle:
                handle.write(
                    json.dumps(
                        dict(
                            command=sys.argv,
                            pid=os.getpid(),
                            finished_at_pst=datetime.now(ZoneInfo("America/Los_Angeles")).strftime(
                                "%Y-%m-%d %H:%M:%S PST"
                            ),
                            elapsed_s=time.monotonic() - process_started,
                            cpu_s=usage.ru_utime + usage.ru_stime + children.ru_utime + children.ru_stime,
                            max_rss_kib=usage.ru_maxrss,
                        )
                    )
                    + "\n"
                )
