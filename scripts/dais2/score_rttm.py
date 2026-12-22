# Copyright 2026 Individual Contributor: Bo Ren
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Score explicit successful or failed requests with the official DAIS-2 CPU scorer."""

import argparse
import importlib.metadata
import json
import math
import subprocess
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote, urlparse

TOOLKIT_COMMIT = "8b142ae2115a8f70785efc42d492034170a578f5"


def toolkit_provenance():
    """Record observed installation provenance without claiming an unverified SHA."""
    distribution = importlib.metadata.distribution("dai-asr-i18n")
    direct_url = json.loads(distribution.read_text("direct_url.json") or "{}")
    actual = direct_url.get("vcs_info", {}).get("commit_id")
    source = "vcs" if actual else "installed_archive"
    dirty = None
    location = urlparse(direct_url.get("url", ""))
    if not actual and direct_url.get("dir_info") is not None and location.scheme == "file":
        checkout = Path(unquote(location.path))
        try:
            actual = subprocess.check_output(
                ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True, timeout=10
            ).strip()
            dirty = bool(
                subprocess.check_output(
                    ["git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=no"],
                    text=True,
                    timeout=10,
                ).strip()
            )
            source = "local_checkout"
        except (OSError, subprocess.SubprocessError):
            actual = None
    if actual and actual != TOOLKIT_COMMIT:
        raise ValueError(f"toolkit commit mismatch: expected {TOOLKIT_COMMIT}, observed {actual}")
    if dirty:
        raise ValueError("toolkit checkout has modified tracked files")
    return {
        "version": distribution.version,
        "expected_commit": TOOLKIT_COMMIT,
        "actual_commit": actual,
        "commit_verification": "verified" if actual else "unverified",
        "installation_kind": source,
        "tracked_checkout_dirty": dirty,
    }


def validate_forced_segments(metadata, reference_segments):
    """Reject disagreement between duplicated JSONL and RTTM reference activity."""
    if "forced_segments" not in metadata:
        return
    from dai_asr_i18n.scoring.diarization import DiarizationSegment

    expected = sorted(
        (segment.speaker, segment.start_s, segment.end_s)
        for item in metadata["forced_segments"]
        for segment in [DiarizationSegment(item["speaker"], item["start_s"], item["end_s"])]
    )
    observed = sorted((segment.speaker, segment.start_s, segment.end_s) for segment in reference_segments)
    if len(expected) != len(observed) or any(
        wanted[0] != found[0]
        or not math.isclose(wanted[1], found[1], abs_tol=1e-8, rel_tol=0)
        or not math.isclose(wanted[2], found[2], abs_tol=1e-8, rel_tol=0)
        for wanted, found in zip(expected, observed, strict=False)
    ):
        raise ValueError("forced_segments and reference RTTM disagree")


def read_records(source):
    """Reject duplicate IDs and malformed JSONL instead of silently losing rows."""
    records = {}
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
                raise ValueError(f"{source}:{line_number}: expected an object with a nonempty string id")
            if row["id"] in records:
                raise ValueError(f"{source}:{line_number}: duplicate id")
            records[row["id"]] = row
    if not records:
        raise ValueError(f"{source}: empty JSONL")
    return records


def read_rttm(source):
    """Read mono SPEAKER rows in seconds, preserving overlap and native gaps."""
    from dai_asr_i18n.scoring.diarization import DiarizationSegment

    sessions = defaultdict(list)
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.split()
            if len(fields) != 10 or fields[0] != "SPEAKER" or fields[2] != "1":
                raise ValueError(f"{source}:{line_number}: expected a ten-field mono SPEAKER RTTM row")
            start, duration = float(fields[3]), float(fields[4])
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"{source}:{line_number}: duration must be finite and positive")
            sessions[fields[1]].append(DiarizationSegment(fields[7], start, start + duration))
    return dict(sessions)


def speaker_texts(record):
    """Validate text sidecars without deriving words or timings from RTTM."""
    texts = record.get("text_by_speaker")
    if texts is None:
        return None
    if not isinstance(texts, dict) or any(
        not isinstance(speaker, str) or not speaker.strip() or not isinstance(text, str)
        for speaker, text in texts.items()
    ):
        raise ValueError("text_by_speaker must map nonempty speaker strings to text strings")
    return texts


def hypothesis_texts(record, language):
    """Apply the official model cleaner before concatenating each speaker text."""
    from dai_asr_i18n.evaluation.hypotheses import hypothesis_text_by_speaker
    from dai_asr_i18n.evaluation.model_text import clean_model_segments

    segments = record.get("text_segments")
    if segments is None:
        texts = speaker_texts(record)
        if texts is None:
            return None
        segments = [{"speaker": speaker, "text": text} for speaker, text in texts.items()]
    if not isinstance(segments, list) or any(
        not isinstance(segment, dict)
        or not isinstance(segment.get("speaker"), str)
        or not segment["speaker"].strip()
        or not isinstance(segment.get("text"), str)
        for segment in segments
    ):
        raise ValueError("text_segments must contain speaker/text string objects")
    blob = {
        "verbatim": {
            "segments": [{"speaker_external_id": segment["speaker"], "text": segment["text"]} for segment in segments]
        }
    }
    return hypothesis_text_by_speaker(clean_model_segments(blob, language))


def score_record(metadata, reference_segments, hypothesis_segments, hypothesis_record):
    """Use score_sample for timing and its public permutation scorer for text."""
    from dai_asr_i18n.evaluation.references import BenchmarkReference
    from dai_asr_i18n.evaluation.scoring import score_sample
    from dai_asr_i18n.scoring import score_speakers
    from dai_asr_i18n.scoring.diarization import DiarizationSegment

    duration = metadata.get("duration_s")
    if (
        isinstance(duration, bool)
        or not isinstance(duration, int | float)
        or not math.isfinite(duration)
        or duration <= 0
    ):
        raise ValueError("duration_s must be finite and positive")
    language = metadata.get("language")
    if not isinstance(language, str) or not language.strip():
        raise ValueError("language is required")
    status = hypothesis_record.get("status")
    if status not in {"ok", "failed"}:
        raise ValueError("hypothesis must explicitly declare status=ok or status=failed")
    if status == "failed" and (
        hypothesis_segments or hypothesis_record.get("text_segments") or hypothesis_record.get("text_by_speaker")
    ):
        raise ValueError("failed requests must not carry hypothesis activity or text")
    validate_forced_segments(metadata, reference_segments)
    reference_text = speaker_texts(metadata)
    hypothesis_text = {} if status == "failed" else hypothesis_texts(hypothesis_record, language)
    reference = BenchmarkReference(
        language=language,
        text_by_speaker=reference_text or {},
        mixed_text="",
        speaker_count_timeline=tuple(
            DiarizationSegment(item["speaker"], item["start_s"], item["end_s"])
            for item in metadata["speaker_count_segments"]
        )
        if "speaker_count_segments" in metadata
        else tuple(reference_segments),
        forced_timeline=tuple(reference_segments),
        evaluation_duration_s=float(duration),
        pseudo_segments=0,
    )
    blob = {
        "verbatim": {
            "segments": [
                {
                    "speaker_external_id": segment.speaker,
                    "start_ms": segment.start_s * 1000,
                    "end_ms": segment.end_s * 1000,
                    "text": "",
                }
                for segment in hypothesis_segments
            ]
        }
    }
    result = score_sample(reference, blob, condition="mono", transcribes=False, diarizes=True)
    if result["unavailable"]:
        raise ValueError("official timing unavailable: {}".format(result["unavailable"]))
    if reference_text is None or hypothesis_text is None:
        result["unavailable"]["cp_text"] = "RTTM has no text; both JSONL sidecars must provide text_by_speaker"
    elif sum(bool(text) for text in reference_text.values()) < 2:
        result["unavailable"]["cp_text"] = (
            "official score_sample omits cp text for fewer than two nonempty reference speakers"
        )
    else:
        unit = "cer" if language in {"zh", "ja", "ko", "th"} else "ser" if language == "vi" else "wer"
        score = score_speakers(reference_text, hypothesis_text, language=language, metric=unit)
        result["metrics"]["cp" + unit] = score.to_dict()
    result["id"] = metadata["id"]
    result["status"] = status
    return result


def aggregate(rows):
    """Sum primitives, never language-average DER or mix cpWER with cpCER."""
    totals = defaultdict(lambda: {"numerator": 0.0, "denominator": 0.0, "recordings": 0})
    for row in rows:
        for metric, score in row["metrics"].items():
            total = totals[metric]
            total["numerator"] += score["numerator"]
            total["denominator"] += score["denominator"]
            total["recordings"] += 1
    for metric, total in totals.items():
        numerator, denominator = total["numerator"], total["denominator"]
        total["value"] = numerator / denominator if denominator else None
        if metric in {"cpwer", "cpcer", "cpser"} and not denominator:
            total["value"] = float(bool(numerator))
    return dict(totals)


def score_files(reference_jsonl, reference_rttm, hypothesis_jsonl, hypothesis_rttm):
    """Require exact ID coverage and score declared failures as official empty predictions."""
    provenance = toolkit_provenance()
    references = read_records(reference_jsonl)
    hypotheses = read_records(hypothesis_jsonl)
    if references.keys() != hypotheses.keys():
        raise ValueError("reference and hypothesis JSONL IDs must match exactly")
    reference_timelines = read_rttm(reference_rttm)
    hypothesis_timelines = read_rttm(hypothesis_rttm)
    if reference_timelines.keys() - references.keys() or hypothesis_timelines.keys() - references.keys():
        raise ValueError("RTTM contains IDs absent from JSONL metadata")
    rows = [
        score_record(
            references[identifier],
            reference_timelines.get(identifier, []),
            hypothesis_timelines.get(identifier, []),
            hypotheses[identifier],
        )
        for identifier in sorted(references)
    ]
    return {
        "toolkit_version": importlib.metadata.version("dai-asr-i18n"),
        "expected_toolkit_commit": TOOLKIT_COMMIT,
        "toolkit_provenance": provenance,
        "protocol": {
            "der_overlap": "include",
            "collars_s": [0.0, 0.25],
            "der_primitives_unit": "milliseconds_of_speaker_time",
            "rates_unit": "fraction_not_percent",
            "reference_rttm": "must already contain forced-word activity merged at gaps <= 0.20 seconds",
            "speaker_count_reference": "sidecar original alignment segments when present; otherwise reference RTTM",
            "text": "official normalizer and per-recording 100% cap; omitted if either side lacks text",
        },
        "records": rows,
        "overall": aggregate(rows),
        "by_language": {
            language: aggregate([row for row in rows if row["language"] == language])
            for language in sorted({row["language"] for row in rows})
        },
    }


def main():
    """Read local scoring inputs only; no model, network, GPU, or HF login required."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-jsonl", type=Path, required=True)
    parser.add_argument("--reference-rttm", type=Path, required=True)
    parser.add_argument("--hypothesis-jsonl", type=Path, required=True)
    parser.add_argument("--hypothesis-rttm", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = score_files(args.reference_jsonl, args.reference_rttm, args.hypothesis_jsonl, args.hypothesis_rttm)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
