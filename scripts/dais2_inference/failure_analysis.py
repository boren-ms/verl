"""CPU-only, internal analysis of saved DAIS-2 outputs; never decodes audio."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

SYSTEMS = ("B0", "M0", "PX", "R-win")
FOCUS = ("id", "de", "vi", "en", "zh")
FLAGS = (
    "empty",
    "short",
    "loop",
    "truncated",
    "early",
    "wrong_language",
    "mixed_language",
    "parse_empty",
    "parsed_short",
    "parsed_early",
    "missing_speaker",
    "missing_timestamp",
)
SOURCE = "inference/00f6706d2"


def read_jsonl(path):
    rows = {}
    with path.open() as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row["id"] in rows:
                    raise ValueError(f"duplicate ID: {path}")
                rows[row["id"]] = row
    return rows


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_rttm(path):
    rows = defaultdict(list)
    for line in path.read_text().splitlines():
        fields = line.split()
        if fields:
            rows[fields[1]].append((float(fields[3]), float(fields[3]) + float(fields[4]), fields[7]))
    return rows


def timeline_parts(reference, hypothesis, original, duration, collar=0.0, skip_overlap=False):
    events = defaultdict(list)
    events[0.0]
    events[duration]
    for category, segments in enumerate((reference, hypothesis, original)):
        for start, end, speaker in segments:
            start, end = max(0.0, start), min(duration, end)
            if end > start:
                events[start].append((category, str(speaker), 1))
                events[end].append((category, str(speaker), -1))
    if collar:
        for index, boundary in enumerate(sorted({value for start, end, _ in reference for value in (start, end)})):
            events[max(0.0, boundary - collar)].append((3, str(index), 1))
            events[min(duration, boundary + collar)].append((3, str(index), -1))
    active = [Counter(), Counter(), Counter(), Counter()]
    result = Counter(
        dict.fromkeys(
            (
                "den_s",
                "miss_overlap_s",
                "miss_nonoverlap_s",
                "fa_pause_s",
                "fa_not_pause_s",
                "fa_outside_original_s",
                "fa_extra_speaker_s",
                "ref_speech_s",
                "ref_overlap_s",
                "hyp_speech_s",
                "hyp_overlap_s",
            ),
            0.0,
        )
    )
    previous = 0.0
    for boundary in sorted(events):
        width = boundary - previous
        reference_count, hypothesis_count, original_count, excluded = [
            sum(count > 0 for count in group.values()) for group in active
        ]
        if excluded or (skip_overlap and reference_count >= 2):
            width = 0
        miss = max(reference_count - hypothesis_count, 0) * width
        false_alarm = max(hypothesis_count - reference_count, 0) * width
        result["den_s"] += reference_count * width
        result["miss_overlap_s" if reference_count >= 2 else "miss_nonoverlap_s"] += miss
        result["fa_pause_s" if reference_count == 0 and original_count > 0 else "fa_not_pause_s"] += false_alarm
        result["fa_outside_original_s"] += false_alarm if reference_count == 0 and original_count == 0 else 0
        result["fa_extra_speaker_s"] += false_alarm if reference_count > 0 else 0
        result["ref_speech_s"] += width if reference_count else 0
        result["ref_overlap_s"] += width if reference_count >= 2 else 0
        result["hyp_speech_s"] += width if hypothesis_count else 0
        result["hyp_overlap_s"] += width if hypothesis_count >= 2 else 0
        for category, speaker, delta in events[boundary]:
            active[category][speaker] += delta
        previous = boundary
    return result


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def aggregate(rows):
    total = Counter()
    for row in rows:
        for name in (
            "den_s",
            "error_s",
            "miss_s",
            "fa_s",
            "conf_s",
            "miss_overlap_s",
            "miss_nonoverlap_s",
            "fa_pause_s",
            "fa_not_pause_s",
            "fa_outside_original_s",
            "fa_extra_speaker_s",
            "duration_s",
            "ref_speech_s",
            "ref_overlap_s",
            "hyp_speech_s",
            "hyp_overlap_s",
            "speaker_abs_error",
        ):
            total[name] += row.get(name, 0)
    total["recordings"] = len(rows)
    output = dict(total)
    for name in (
        "error",
        "miss",
        "fa",
        "conf",
        "miss_overlap",
        "miss_nonoverlap",
        "fa_pause",
        "fa_not_pause",
        "fa_outside_original",
        "fa_extra_speaker",
    ):
        output[name + "_rate"] = rate(total[name + "_s"], total["den_s"])
    output["ref_overlap_ratio"] = rate(total["ref_overlap_s"], total["ref_speech_s"])
    output["hyp_overlap_ratio"] = rate(total["hyp_overlap_s"], total["hyp_speech_s"])
    output["speaker_mae"] = rate(total["speaker_abs_error"], len(rows))
    return output


class LanguageAudit:
    def __init__(self):
        from lingua import LanguageDetectorBuilder

        self.detector = LanguageDetectorBuilder.from_all_spoken_languages().with_low_accuracy_mode().build()
        self.identify = lru_cache(maxsize=100000)(self._identify)

    def _identify(self, text):
        scores = self.detector.compute_language_confidence_values(text)
        if not scores:
            return "unknown", 0.0, 0.0
        return scores[0].language.iso_code_639_1.name.lower(), scores[0].value, scores[0].value - scores[1].value

    def audit(self, texts, target):
        text = " ".join(texts)
        letters = sum(character.isalpha() for character in text)
        chinese = sum("\u4e00" <= character <= "\u9fff" for character in text)
        label, confidence, margin = self.identify(text) if letters else ("unknown", 0, 0)
        weights = Counter()
        for segment in texts:
            count = sum(character.isalpha() for character in segment)
            if count < 30:
                weights["unknown"] += count
                continue
            guess, score, gap = self.identify(segment)
            weights[guess if score >= 0.6 and gap >= 0.2 else "unknown"] += count
        compatible = {target, "ms"} if target == "id" else {target}
        target_share = sum(weights[key] for key in compatible) / max(1, letters)
        english_share = weights["en"] / max(1, letters)
        chinese_share = chinese / max(1, letters)
        different_share = sum(value for key, value in weights.items() if key not in compatible | {"unknown"}) / max(
            1, letters
        )
        wrong = letters >= 30 and label not in compatible and confidence >= 0.6 and margin >= 0.2
        mixed = target_share >= 0.2 and different_share >= 0.2
        if not letters:
            category = "empty"
        elif mixed:
            category = "mixed"
        elif wrong:
            category = "english_candidate" if label == "en" else "chinese_candidate" if label == "zh" else "other"
        elif label in compatible and confidence >= 0.6 and margin >= 0.2:
            category = "target"
        else:
            category = "uncertain"
        return {
            "detected_language": label,
            "language_confidence": confidence,
            "language_margin": margin,
            "language_category": category,
            "target_letter_share": target_share,
            "english_letter_share": english_share,
            "chinese_letter_share": chinese_share,
            "unknown_letter_share": weights["unknown"] / max(1, letters),
            "wrong_language": wrong,
            "mixed_language": mixed,
        }


def segments_as_tuples(segments):
    return [(segment["start_s"], segment["end_s"], str(segment["speaker"])) for segment in segments]


def raw_content(windows):
    return [
        piece.strip()
        for window in windows
        for piece in re.split(r"\[[^\[\]]*\]|<[^<>]*>", window["raw"])
        if piece.strip()
    ]


def raw_format_diagnostics(windows):
    text_windows = [
        window for window in windows if any(character.isalpha() for character in " ".join(raw_content([window])))
    ]
    markers = [
        float(marker) + window["offset"]
        for window in windows
        for marker in re.findall(r"\[(\d+(?:\.\d+)?)\]", window["raw"])
    ]
    return {
        "missing_speaker": any(not re.search(r"\[S\d+\]", window["raw"]) for window in text_windows),
        "missing_timestamp": any(len(re.findall(r"\[(\d+(?:\.\d+)?)\]", window["raw"])) < 2 for window in text_windows),
        "raw_last_marker_s": max(markers) if markers else None,
        "raw_marker_count": len(markers),
    }


def check_close(observed, expected, context, tolerance=0.00005):
    if not math.isclose(observed, expected, rel_tol=1e-8, abs_tol=tolerance):
        raise ValueError(f"primitive mismatch {context}: {observed} != {expected}")


def verify_inventory(root, inventory_paths):
    verified = []
    for kind, inventory_path in inventory_paths.items():
        for item in json.loads(inventory_path.read_text())["files"]:
            path = root / kind / item["path"]
            if not path.exists():
                continue
            payload = path.read_bytes()
            if len(payload) != item["size"] or hashlib.sha256(payload).hexdigest() != item["sha256"]:
                raise ValueError(f"input checksum mismatch: {kind}/{item['path']}")
            verified.append({"path": f"{kind}/{item['path']}", "sha256": item["sha256"], "size": item["size"]})
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--inventories", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("require CUDA_VISIBLE_DEVICES='' for CPU-only analysis")
    args.output.mkdir(parents=True, exist_ok=True)
    verified = verify_inventory(args.root, {kind: args.inventories / f"{kind}.json" for kind in ("runs", "scores")})
    manifests = {}
    for path in sorted(args.manifests.glob("public-*.jsonl")):
        manifests.update(read_jsonl(path))
    if len(manifests) != 1413:
        raise ValueError("require all 1413 recordings")
    language_audit = LanguageAudit()
    from vibevoice_asr.moss.format import has_loop

    records, failures, examples, protocol_rows = [], [], [], []
    for system in SYSTEMS:
        for repeat in (1, 2):
            run = f"{system}/r{repeat}"
            raw_rows = {}
            if system in ("M0", "PX"):
                for path in sorted((args.root / "runs" / run).glob("w*/decode/details.raw.jsonl")):
                    for identifier, row in read_jsonl(path).items():
                        if identifier in raw_rows:
                            raise ValueError("duplicate raw recording")
                        raw_rows[identifier] = row
                if set(raw_rows) != set(manifests):
                    raise ValueError(f"incomplete raw coverage {run}")
            run_rows = []
            for path in sorted((args.root / "scores" / run).glob("*/official.raw.json")):
                language = path.parent.name
                official = json.loads(path.read_text())
                hypotheses = read_rttm(path.with_name("hypothesis.rttm"))
                detail_path = path.with_name("details.jsonl")
                details = read_jsonl(detail_path) if system in ("M0", "PX") and language in FOCUS else {}
                protocol = json.loads((path.parent / "protocol.raw/scores.json").read_text())
                for observed in official["records"]:
                    identifier = observed["id"]
                    reference = manifests[identifier]
                    metrics = observed["metrics"]
                    hypothesis = hypotheses.get(identifier, [])
                    timeline = timeline_parts(
                        segments_as_tuples(reference["reference_segments"]),
                        hypothesis,
                        segments_as_tuples(reference["speaker_count_segments"]),
                        reference["evaluation_duration_s"],
                    )
                    record = {
                        "run": run,
                        "system": system,
                        "repeat": repeat,
                        "language": language,
                        "id": identifier,
                        "overlap_bucket": reference["overlap_type"],
                        "duration_s": reference["duration"],
                        **timeline,
                        "error_s": metrics["der_forced"]["numerator"] / 1000,
                        "miss_s": metrics["der_forced_miss"]["numerator"] / 1000,
                        "fa_s": metrics["der_forced_fa"]["numerator"] / 1000,
                        "conf_s": metrics["der_forced_conf"]["numerator"] / 1000,
                        "reference_speakers": reference["n_speakers"],
                        "hypothesis_speakers": len({segment[2] for segment in hypothesis}),
                        "speaker_abs_error": metrics["spk_count_mae"]["numerator"],
                        "source": f"{SOURCE}/scores/{run}/{language}/official.raw.json",
                    }
                    check_close(record["den_s"], metrics["der_forced"]["denominator"] / 1000, run + ":den")
                    check_close(record["miss_overlap_s"] + record["miss_nonoverlap_s"], record["miss_s"], run + ":miss")
                    check_close(record["fa_pause_s"] + record["fa_not_pause_s"], record["fa_s"], run + ":fa")
                    check_close(
                        record["fa_not_pause_s"],
                        record["fa_outside_original_s"] + record["fa_extra_speaker_s"],
                        run + ":fa split",
                    )
                    record["den_s"] = metrics["der_forced"]["denominator"] / 1000
                    record["der"] = rate(record["error_s"], record["den_s"])
                    run_rows.append(record)
                    protocol_score = protocol["der"]["collar0.25_nooverlap"]["per_session"][identifier]
                    protocol_parts = timeline_parts(
                        segments_as_tuples(reference["reference_segments"]),
                        hypothesis,
                        segments_as_tuples(reference["speaker_count_segments"]),
                        reference["evaluation_duration_s"],
                        collar=0.25,
                        skip_overlap=True,
                    )
                    for component, computed in (
                        ("den", protocol_parts["den_s"]),
                        ("miss", protocol_parts["miss_nonoverlap_s"]),
                        ("fa", protocol_parts["fa_pause_s"] + protocol_parts["fa_not_pause_s"]),
                    ):
                        expected_key = {
                            "den": "scored_speaker_time",
                            "miss": "missed_speaker_time",
                            "fa": "falarm_speaker_time",
                        }[component]
                        check_close(
                            computed, protocol_score[expected_key], run + ":protocol:" + component, tolerance=0.001
                        )
                    protocol_rows.append(
                        {
                            "run": run,
                            "system": system,
                            "repeat": repeat,
                            "language": language,
                            "id": identifier,
                            "overlap_bucket": reference["overlap_type"],
                            **protocol_parts,
                            "den_s": protocol_score["scored_speaker_time"],
                            "miss_s": protocol_score["missed_speaker_time"],
                            "fa_s": protocol_score["falarm_speaker_time"],
                            "conf_s": protocol_score["speaker_error_time"],
                            "error_s": sum(
                                protocol_score[key]
                                for key in ("missed_speaker_time", "falarm_speaker_time", "speaker_error_time")
                            ),
                            "source": f"{SOURCE}/scores/{run}/{language}/protocol.raw/scores.json",
                        }
                    )
                    if identifier not in details:
                        continue
                    detail = details[identifier]
                    segments = json.loads(detail["raw_response"])
                    parsed_text = " ".join(segment.get("Content", "") for segment in segments)
                    raw = raw_rows[identifier]
                    raw_texts = [window["raw"] for window in raw["windows"]]
                    texts = raw_content(raw["windows"])
                    output_text = " ".join(texts)
                    format_diagnostics = raw_format_diagnostics(raw["windows"])
                    if language == "zh":
                        output_words = sum(character.isalnum() for character in output_text)
                        parsed_words = sum(character.isalnum() for character in parsed_text)
                        reference_words = sum(character.isalnum() for character in reference["text"])
                    else:
                        output_words = len(output_text.split())
                        parsed_words = len(parsed_text.split())
                        reference_words = len(reference["text"].split())
                    word_ratio = output_words / max(reference_words, 1)
                    parsed_ratio = parsed_words / max(reference_words, 1)
                    loop = any(has_loop(text) for text in raw_texts)
                    if "moss_loop" in detail and detail["moss_loop"] != loop:
                        raise ValueError("saved/upstream loop flag mismatch")
                    failure = {
                        "run": run,
                        "system": system,
                        "repeat": repeat,
                        "language": language,
                        "id": identifier,
                        "overlap_bucket": reference["overlap_type"],
                        "duration_s": reference["duration"],
                        "den_s": record["den_s"],
                        "error_s": record["error_s"],
                        "der": record["der"],
                        "reference_words": reference_words,
                        "output_words": output_words,
                        "word_ratio": word_ratio,
                        "parsed_words": parsed_words,
                        "parsed_word_ratio": parsed_ratio,
                        "parsed_segment_count": len(segments),
                        "word_unit": "characters" if language == "zh" else "whitespace_words",
                        "empty": not output_text.strip(),
                        "parse_empty": not parsed_text.strip(),
                        "short": word_ratio < 0.3,
                        "parsed_short": parsed_ratio < 0.3,
                        "loop": loop,
                        "truncated": any(window["truncated"] for window in raw["windows"]),
                        "early": bool(hypothesis)
                        and reference["duration"] - max(segment[1] for segment in hypothesis) > 30,
                        "parsed_early": reference["duration"] - max((segment[1] for segment in hypothesis), default=0)
                        > 30,
                        "last_end_s": max((segment[1] for segment in hypothesis), default=0),
                        **format_diagnostics,
                        "reference_speakers": record["reference_speakers"],
                        "hypothesis_speakers": record["hypothesis_speakers"],
                        "speaker_abs_error": record["speaker_abs_error"],
                        **language_audit.audit(texts, language),
                        "source": f"{SOURCE}/runs/{run}/w*/decode/details.raw.jsonl",
                    }
                    failures.append(failure)
                    if repeat == 1:
                        examples.append(
                            {
                                "run": run,
                                "language": language,
                                "id": identifier,
                                "der": record["der"],
                                "word_ratio": word_ratio,
                                "flags": [flag for flag in FLAGS if failure[flag]],
                                "language_category": failure["language_category"],
                                "head": raw_texts[0][:180],
                                "tail": raw_texts[-1][-180:],
                            }
                        )
            if {row["id"] for row in run_rows} != set(manifests):
                raise ValueError(f"incomplete official coverage {run}")
            records.extend(run_rows)
            print(f"已完成 {run}：{len(run_rows)} 条", flush=True)
    scope_rows = []
    for protocol_name, source_rows in (("official_c0_overlap", records), ("protocol_c025_nooverlap", protocol_rows)):
        for system in SYSTEMS:
            for repeat in (1, 2, "pooled"):
                selected = [
                    row
                    for row in source_rows
                    if row["system"] == system and (repeat == "pooled" or row["repeat"] == repeat)
                ]
                scopes = [("Overall", "all", selected)]
                scopes.extend(
                    (language, "all", [row for row in selected if row["language"] == language])
                    for language in sorted({row["language"] for row in selected})
                )
                scopes.extend(
                    ("Overall", bucket, [row for row in selected if row["overlap_bucket"] == bucket])
                    for bucket in ("low", "medium", "high")
                )
                scopes.extend(
                    (
                        language,
                        bucket,
                        [row for row in selected if row["language"] == language and row["overlap_bucket"] == bucket],
                    )
                    for language in sorted({row["language"] for row in selected})
                    for bucket in ("low", "medium", "high")
                )
                for language, bucket, selected_rows in scopes:
                    if selected_rows:
                        scope_rows.append(
                            {
                                "protocol": protocol_name,
                                "system": system,
                                "repeat": repeat,
                                "language": language,
                                "overlap_bucket": bucket,
                                **aggregate(selected_rows),
                                "source_runs": f"{system}/r1+{system}/r2"
                                if repeat == "pooled"
                                else f"{system}/r{repeat}",
                            }
                        )
    scope_baselines = {
        (row["protocol"], row["repeat"], row["language"], row["overlap_bucket"]): row["error_rate"]
        for row in scope_rows
        if row["system"] == "B0"
    }
    for row in scope_rows:
        baseline = scope_baselines[(row["protocol"], row["repeat"], row["language"], row["overlap_bucket"])]
        row.update(
            {
                "baseline_der_A": baseline,
                "system_der_B": row["error_rate"],
                "gain_1_minus_B_over_A": 1 - row["error_rate"] / baseline if baseline else None,
            }
        )
    for rows in (records, protocol_rows):
        baselines = {
            (row["repeat"], row["id"]): rate(row["error_s"], row["den_s"]) for row in rows if row["system"] == "B0"
        }
        for row in rows:
            baseline = baselines[(row["repeat"], row["id"])]
            observed = rate(row["error_s"], row["den_s"])
            row.update(
                {
                    "baseline_der_A": baseline,
                    "system_der_B": observed,
                    "gain_1_minus_B_over_A": 1 - observed / baseline if baseline else None,
                }
            )
    record_baselines = {(row["repeat"], row["id"]): row["baseline_der_A"] for row in records if row["system"] == "B0"}
    for row in failures:
        baseline = record_baselines[(row["repeat"], row["id"])]
        row.update(
            {
                "baseline_der_A": baseline,
                "system_der_B": row["der"],
                "gain_1_minus_B_over_A": 1 - row["der"] / baseline if baseline else None,
            }
        )
    failure_scopes = []
    for system in ("M0", "PX"):
        for repeat in (1, 2, "pooled"):
            for language in FOCUS:
                selected = [
                    row
                    for row in failures
                    if row["system"] == system
                    and row["language"] == language
                    and (repeat == "pooled" or row["repeat"] == repeat)
                ]
                denominator = sum(row["den_s"] for row in selected)
                error = sum(row["error_s"] for row in selected)
                full = rate(error, denominator)
                for flag in FLAGS:
                    flagged = [row for row in selected if row[flag]]
                    removed_error = sum(row["error_s"] for row in flagged)
                    removed_den = sum(row["den_s"] for row in flagged)
                    after = rate(error - removed_error, denominator - removed_den)
                    failure_scopes.append(
                        {
                            "system": system,
                            "repeat": repeat,
                            "language": language,
                            "failure": flag,
                            "count": len(flagged),
                            "total_count": len(selected),
                            "fraction": len(flagged) / len(selected),
                            "audio_duration_s": sum(row["duration_s"] for row in flagged),
                            "unique_recordings": len({row["id"] for row in flagged}),
                            "unique_audio_duration_s": sum({row["id"]: row["duration_s"] for row in flagged}.values()),
                            "reference_speaker_s": removed_den,
                            "error_s": removed_error,
                            "error_share": rate(removed_error, error),
                            "full_der_A": full,
                            "without_flag_der_B": after,
                            "gain_1_minus_B_over_A": 1 - after / full if after is not None and full else None,
                            "source_runs": f"{system}/r1+{system}/r2" if repeat == "pooled" else f"{system}/r{repeat}",
                        }
                    )
    counterfactuals = []
    for system in SYSTEMS:
        selected = [row for row in records if row["system"] == system]
        total = aggregate(selected)
        without_id = aggregate([row for row in selected if row["language"] != "id"])
        no_overlap_miss = (total["error_s"] - total["miss_overlap_s"]) / total["den_s"]
        counterfactuals.append(
            {
                "system": system,
                "source_runs": f"{system}/r1+{system}/r2",
                "full_der_A": total["error_rate"],
                "no_overlap_miss_der_B": no_overlap_miss,
                "no_overlap_miss_gain": 1 - no_overlap_miss / total["error_rate"],
                "without_id_der_B": without_id["error_rate"],
                "without_id_gain": 1 - without_id["error_rate"] / total["error_rate"],
                "full_den_s": total["den_s"],
                "full_error_s": total["error_s"],
                "overlap_miss_s": total["miss_overlap_s"],
                "without_id_den_s": without_id["den_s"],
                "without_id_error_s": without_id["error_s"],
            }
        )
    transitions = []
    indexed = {(row["system"], row["repeat"], row["id"]): row for row in failures}
    for language in FOCUS:
        pairs = [
            (row, indexed[("PX", row["repeat"], row["id"])])
            for row in failures
            if row["system"] == "M0" and row["language"] == language
        ]
        for flag in FLAGS:
            transitions.append(
                {
                    "language": language,
                    "failure": flag,
                    "pairs": len(pairs),
                    "fixed": sum(first[flag] and not second[flag] for first, second in pairs),
                    "persistent": sum(first[flag] and second[flag] for first, second in pairs),
                    "new": sum(not first[flag] and second[flag] for first, second in pairs),
                    "source_runs": "M0/r1+M0/r2 paired PX/r1+PX/r2",
                }
            )
    selected_examples = []
    for language in FOCUS:
        candidates = [row for row in examples if row["language"] == language and row["run"] == "M0/r1"]
        chosen = []
        for flag in (
            "wrong_language",
            "missing_speaker",
            "missing_timestamp",
            "parse_empty",
            "loop",
            "truncated",
            "early",
            "short",
        ):
            eligible = [row for row in candidates if flag in row["flags"] and row not in chosen]
            if eligible:
                chosen.append(max(eligible, key=lambda row: row["der"]))
            if len(chosen) == 3:
                break
        for row in sorted(candidates, key=lambda row: row["der"], reverse=True):
            if len(chosen) == 3:
                break
            if row not in chosen:
                chosen.append(row)
        for row in chosen:
            selected_examples.append(row)
            selected_examples.append(
                next(other for other in examples if other["id"] == row["id"] and other["run"] == "PX/r1")
            )
    write_csv(args.output / "per-recording.csv", records)
    write_csv(args.output / "protocol-per-recording.csv", protocol_rows)
    write_csv(args.output / "failure-per-recording.csv", failures)
    write_csv(args.output / "scopes.csv", scope_rows)
    write_csv(args.output / "failure-scopes.csv", failure_scopes)
    write_csv(args.output / "paired-transitions.csv", transitions)
    write_csv(args.output / "counterfactuals.csv", counterfactuals)
    (args.output / "examples.json").write_text(json.dumps(selected_examples, ensure_ascii=False, indent=2) + "\n")
    receipt = {
        "created_at_pst": datetime.now(ZoneInfo("America/Los_Angeles")).strftime("%Y-%m-%d %H:%M:%S PST"),
        "hostname": os.uname().nodename,
        "nice": os.nice(0),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "verified_inputs": verified,
        "official_recordings": len(records),
        "protocol_recordings": len(protocol_rows),
        "failure_recordings": len(failures),
        "lingua_version": importlib.metadata.version("lingua-language-detector"),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "manifest_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in args.manifests.glob("public-*.jsonl")
        },
        "gated_internal_only": True,
        "no_audio_read": True,
        "no_new_decode": True,
        "primitive_validation": "every record denominator/miss/FA matches official within 0.00005 seconds",
    }
    (args.output / "provenance.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
