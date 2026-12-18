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

"""CPU-only checks for DAIS-2 public-data export and offline RTTM scoring."""

import json

import pytest

from scripts.dais2.audit_transfer import compare, inventory
from scripts.dais2.export_leaderboard import diarization_rows, extract_public_data, sca_denominators
from scripts.dais2.prepare_testsets import overlap_bucket, reference_record, rttm_rows, validate_clip
from scripts.dais2.score_rttm import aggregate, hypothesis_texts, read_records, read_rttm, score_files, score_record

pytest.importorskip("dai_asr_i18n", reason="DAIS-2 requires its dedicated CPU dependency environment")


def test_official_model_cleaner_preserves_segment_boundaries():
    result = hypothesis_texts(
        {
            "text_segments": [
                {"speaker": "alice", "text": "speaker_A|>"},
                {"speaker": "alice", "text": "hello [noise] world"},
            ]
        },
        "en",
    )
    assert result["alice"] == "hello world"


@pytest.mark.parametrize(
    "header,accepted",
    [
        ("# Copyright 2026 Individual Contributor: Bo Ren", True),
        ("# Copyright 2030 Individual Contributor: Another Contributor", True),
        ("# Copyright 2024 Bytedance Ltd. and/or its affiliates", True),
        ("# Copyright 2026 Individual Contributor: ", False),
        ("# Copyright 2026 Individual Contributor: \nnot a header", False),
        ("# Copyright invalid Individual Contributor: Bo Ren", False),
        ("# No copyright declaration", False),
    ],
)
def test_license_checker_individual_years(header, accepted):
    import runpy
    from pathlib import Path

    checker = runpy.run_path(str(Path(__file__).parents[1] / "special_sanity/check_license.py"))
    assert checker["has_license_header"](header) is accepted


def test_transfer_audit_requires_every_file_and_digest(tmp_path):
    (tmp_path / "audio.flac").write_bytes(b"synthetic")
    local = inventory(tmp_path)
    remote = [
        {
            "name": "internal/raw/audio.flac",
            "properties": {"contentLength": 9, "contentSettings": {"contentMd5": local["files"][0]["md5_base64"]}},
        }
    ]
    assert compare(local, remote, "internal/raw")["md5_verified_files"] == 1
    with pytest.raises(ValueError, match="coverage"):
        compare(local, [], "internal/raw")
    remote[0]["properties"]["contentLength"] = 1
    with pytest.raises(ValueError, match="size"):
        compare(local, remote, "internal/raw")
    remote[0]["properties"]["contentLength"] = 9
    remote[0]["properties"]["contentSettings"]["contentMd5"] = "wrong"
    with pytest.raises(ValueError, match="MD5"):
        compare(local, remote, "internal/raw")


@pytest.mark.parametrize(
    "metric,value,accepted",
    [
        ("der_forced", 8.650734243542135e-16, True),
        ("der_forced", 1e-10, False),
        ("cp_wer", 0, True),
        ("cp_wer", 0.001, False),
        ("sca", 1, True),
        ("sca", 0.99, False),
        ("der_forced", float("nan"), False),
        ("der_forced", float("inf"), False),
    ],
)
def test_reference_self_score_roundoff_is_bounded(metric, value, accepted):
    from scripts.dais2.validate_prepared import check_self_scores

    metrics = {metric: {"value": value}}
    if accepted:
        check_self_scores("ar", metrics)
        assert metrics[metric]["value"] == value
    else:
        with pytest.raises(ValueError, match="reference self-score mismatch"):
            check_self_scores("ar", metrics)


@pytest.mark.parametrize(
    "texts,missing,accepted",
    [
        ({"alice": "hello", "bob": ""}, {"cp_text": "official ineligible"}, True),
        ({"alice": "hello", "bob": "world"}, {"cp_text": "missing output"}, False),
        (None, {"cp_text": "missing reference"}, False),
        ({"alice": "hello", "bob": ""}, {"der_forced": "missing timing"}, False),
    ],
)
def test_reference_self_score_preserves_official_cp_ineligibility(texts, missing, accepted):
    from scripts.dais2.validate_prepared import known_self_score_unavailable

    records = [{"id": "synthetic", "unavailable": missing}]
    references = {"synthetic": {"text_by_speaker": texts}}
    if accepted:
        assert known_self_score_unavailable(records, references) == records
    else:
        with pytest.raises(ValueError, match="unexpected reference self-score unavailable"):
            known_self_score_unavailable(records, references)


@pytest.mark.parametrize("fraction,bucket", [(0, "low"), (0.0999, "low"), (0.1, "medium"), (0.2, "high"), (1, "high")])
def test_overlap_boundaries(fraction, bucket):
    assert overlap_bucket(fraction) == bucket


@pytest.mark.parametrize("fraction", [-0.1, 1.1, float("nan"), "low"])
def test_invalid_overlap_fraction(fraction):
    with pytest.raises(ValueError):
        overlap_bucket(fraction)


def test_clip_metadata_fail_closed():
    from types import SimpleNamespace

    clip = SimpleNamespace(
        clip_id="clip",
        language="en",
        audio={"ch1": None, "ch2": None},
        metadata={"benchmark_set": "private", "version": "v1", "clip_overlap_frac": 0.1, "overlap_type": "medium"},
    )
    with pytest.raises(ValueError, match="public"):
        validate_clip(clip)
    clip.metadata["benchmark_set"] = "public"
    assert validate_clip(clip) == "medium"
    clip.metadata["overlap_type"] = "low"
    with pytest.raises(ValueError, match="overlap"):
        validate_clip(clip)


def test_reference_sidecar_preserves_count_timeline():
    from types import SimpleNamespace

    from dai_asr_i18n.evaluation.references import BenchmarkReference
    from dai_asr_i18n.scoring.diarization import DiarizationSegment

    forced = (DiarizationSegment("alice", 0, 1), DiarizationSegment("bob", 1, 2))
    counts = forced + (DiarizationSegment("silent", 2, 3),)
    reference = BenchmarkReference(
        language="en",
        text_by_speaker={"alice": "hello", "bob": "morning"},
        mixed_text="hello morning",
        forced_timeline=forced,
        speaker_count_timeline=counts,
        evaluation_duration_s=4,
        pseudo_segments=0,
    )
    metadata = reference_record(SimpleNamespace(clip_id="clip", transcript=(), word_alignments={}), reference)
    result = score_record(metadata, forced, forced, {"status": "ok", "text_by_speaker": reference.text_by_speaker})
    assert result["metrics"]["sca"]["value"] == 0
    assert result["metrics"]["spk_count_mae"]["value"] == 1
    assert rttm_rows("clip", forced)[0].split()[7] == "alice"


@pytest.mark.parametrize("source_change", [None, "checksum", "duration"])
def test_prepare_synthetic_all_languages(tmp_path, monkeypatch, source_change):
    import hashlib
    from types import SimpleNamespace

    import numpy as np
    import soundfile as sf
    from dai_asr_i18n.datasets.models import (
        AlignedWord,
        AudioAsset,
        BenchmarkClip,
        TranscriptSegment,
        WordAlignmentSegment,
    )

    from scripts.dais2.prepare_testsets import LANGUAGES, prepare

    source = tmp_path / "source"
    source.mkdir()
    for channel in ("ch1", "ch2"):
        sf.write(source / f"{channel}.wav", np.zeros(32000), 16000, subtype="PCM_16")
    if source_change == "duration":
        sf.write(source / "ch1.wav", np.zeros(16000), 16000, subtype="PCM_16")
    digests = {
        channel: hashlib.sha256((source / f"{channel}.wav").read_bytes()).hexdigest() for channel in ("ch1", "ch2")
    }
    clips = []
    for language in LANGUAGES:
        clips.append(
            BenchmarkClip(
                clip_id=f"synthetic-{language}",
                language=language,
                duration_s=2,
                audio={channel: AudioAsset(f"{channel}.wav", digests[channel], 2) for channel in ("ch1", "ch2")},
                references={},
                word_alignments={
                    channel: (
                        WordAlignmentSegment(
                            0,
                            2,
                            None,
                            (
                                AlignedWord("aligned", 0.1, 0.5),
                                AlignedWord("words", 0.7, 1.0),
                                AlignedWord("only", 1.20001, 1.5),
                            ),
                        ),
                    )
                    for channel in ("ch1", "ch2")
                },
                transcript=(TranscriptSegment("ch1", "hello world"), TranscriptSegment("ch2", "good morning")),
                metadata={"benchmark_set": "public", "version": "v2", "clip_overlap_frac": 0.3, "overlap_type": "high"},
            )
        )
    monkeypatch.setattr(
        "dai_asr_i18n.datasets.validation.load_selection",
        lambda root: SimpleNamespace(clips=clips, resolved_revision="b" * 40, selection_sha256="c" * 64),
    )
    output = tmp_path / "prepared"
    if source_change == "checksum":
        sf.write(source / "ch1.wav", np.ones(32000) * 0.1, 16000, subtype="PCM_16")
    if source_change is not None:
        with pytest.raises(ValueError, match=f"{source_change} mismatch"):
            prepare(source, output, "az://internal/container/prepared")
        assert not output.exists()
        return
    prepare(source, output, "az://internal/container/prepared")
    receipt = json.loads((output / "prepare-receipt.json").read_text())
    assert receipt["source_audio_verification"]["files_checked"] == 42
    assert receipt["mono_mix_manifest"]["policy"] == "mono-mix-v1"
    manifest = json.loads((output / "manifests/public-en.jsonl").read_text())
    assert manifest["audio_path"] == "az://internal/container/prepared/audio/synthetic-en.wav"
    assert manifest["n_speakers"] == 2
    assert manifest["version"] == "v2"
    reference = json.loads((output / "references/en/official.jsonl").read_text())
    assert len(reference["speaker_count_segments"]) == 2
    assert reference["text_by_speaker"] == {"1": "hello world", "2": "good morning"}
    assert manifest["reference_text_source"] == "transcript"
    expected_words = ["aligned", "aligned", "words", "words", "only", "only"]
    assert [word["text"] for word in manifest["reference_words"]] == expected_words
    expected_forced = [
        {"speaker": speaker, "start_s": start, "end_s": end}
        for speaker in ("1", "2")
        for start, end in ((0.1, 1.0), (1.20001, 1.5))
    ]
    assert reference["forced_segments"] == expected_forced
    assert (output / "references/en/reference.rttm").read_text().count("SPEAKER") == 4
    for filename in ("reference.seglst.json", "speaker_words.seglst.json"):
        sidecar = json.loads((output / "references/en" / filename).read_text())
        assert [word["words"] for word in sidecar] == [word["text"] for word in manifest["reference_words"]]
        assert [word["start_time"] for word in sidecar] == [word["start_s"] for word in manifest["reference_words"]]
    assert json.loads((output / "prepare-receipt.json").read_text())["recordings"] == 21
    from scripts.dais2.validate_prepared import validate

    validation = tmp_path / "validation"
    validate(output, validation)
    summary = json.loads((validation / "validation-summary.json").read_text())
    assert summary["overall"]["sca"]["value"] == 1
    assert summary["overall"]["der_forced"]["value"] == 0


def write_jsonl(destination, rows):
    """Save synthetic sidecars only."""
    destination.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_export_uses_public_not_initial_data():
    payload = {"systems": [], "results": []}
    flight = json.dumps({"initialData": {"wrong": True}, "publicData": payload})
    html = "<script>self.__next_f.push(" + json.dumps([1, flight]) + ")</script>"
    assert extract_public_data(html) == payload
    with pytest.raises(ValueError, match="publicData"):
        extract_public_data("<html></html>")


def test_export_missing_bucket_metrics_remain_blank():
    payload = {
        "systems": [{"id": "model", "name": "Model"}],
        "results": [
            {"model": "model", "language": "en", "channel": "mono", "metric": metric, "score": score}
            for metric, score in (("der", 20.0), ("cpwer", 8.0), ("sca", 100.0), ("der_low", 5.0))
        ],
    }
    rows = diarization_rows(payload)
    assert rows[0]["cpwer"] == 8.0
    assert rows[1]["overlap_bucket"] == "low"
    assert rows[1]["der"] == 5.0
    assert rows[1]["cpwer"] is None
    assert rows[1]["sca"] is None


def test_sca_counts_are_compatible_not_unique():
    payload = {"results": [{"language": "en", "channel": "mono", "metric": "sca", "score": 100 * 57 / 58}]}
    english = next(row for row in sca_denominators(payload) if row["language"] == "en")
    assert english["minimum_compatible_count"] == 58
    assert "116" in english["candidate_counts_le_1000"].split(";")


def test_rttm_synthetic_reference_self_score(tmp_path):
    reference = tmp_path / "reference.jsonl"
    hypothesis = tmp_path / "hypothesis.jsonl"
    rttm = tmp_path / "reference.rttm"
    rttm.write_text("SPEAKER clip 1 0 2 <NA> <NA> alice <NA> <NA>\nSPEAKER clip 1 1 2 <NA> <NA> bob <NA> <NA>\n")
    text = {"alice": "hello world", "bob": "good morning"}
    write_jsonl(reference, [{"id": "clip", "language": "en", "duration_s": 4, "text_by_speaker": text}])
    write_jsonl(hypothesis, [{"id": "clip", "status": "ok", "text_by_speaker": text}])
    result = score_files(reference, rttm, hypothesis, rttm)
    scores = result["overall"]
    for metric in ("der_forced", "der_forced_c25", "jer_forced", "cpwer"):
        assert scores[metric]["value"] == 0
    assert scores["sca"]["value"] == 1
    assert scores["spk_count_mae"]["value"] == 0
    assert scores["der_forced"]["denominator"] == 4000


def test_rttm_requires_explicit_empty_success(tmp_path):
    metadata = {"id": "clip", "language": "en", "duration_s": 2}
    from dai_asr_i18n.scoring.diarization import DiarizationSegment

    reference = [DiarizationSegment("alice", 0, 1)]
    with pytest.raises(ValueError, match="status=ok or status=failed"):
        score_record(metadata, reference, [], {"id": "clip"})
    result = score_record(metadata, reference, [], {"id": "clip", "status": "ok"})
    assert result["metrics"]["der_forced"]["value"] == 1
    assert "cp_text" in result["unavailable"]
    assert "cpwer" not in result["metrics"]


@pytest.mark.parametrize("language,metric", [("en", "cpwer"), ("zh", "cpcer"), ("vi", "cpser")])
def test_mixed_success_failure_matches_official(language, metric):
    from dai_asr_i18n.evaluation.references import BenchmarkReference
    from dai_asr_i18n.evaluation.scoring import score_sample
    from dai_asr_i18n.scoring.diarization import DiarizationSegment

    timeline = (DiarizationSegment("alice", 0, 1), DiarizationSegment("bob", 1, 2))
    texts = {"alice": "hello world", "bob": "good morning"}
    metadata = {"id": "clip", "language": language, "duration_s": 3, "text_by_speaker": texts}
    reference = BenchmarkReference(language, texts, "", timeline, timeline, 3, 0)
    official = score_sample(
        reference, {"verbatim": {"segments": []}}, condition="mono", transcribes=True, diarizes=True
    )
    failed = score_record(metadata, timeline, [], {"status": "failed"})
    success = score_record(metadata, timeline, timeline, {"status": "ok", "text_by_speaker": texts})
    assert failed["status"] == "failed"
    combined = aggregate([success, failed])
    for name in ("der_forced", "der_forced_c25", "jer_forced", "sca", "spk_count_mae", metric):
        for field in ("value", "numerator", "denominator"):
            assert failed["metrics"][name][field] == pytest.approx(official["metrics"][name][field])
        assert combined[name]["recordings"] == 2
    assert combined["der_forced"]["value"] == 0.5
    assert combined["sca"]["value"] == 0.5
    assert combined[metric]["value"] == 0.5
    with pytest.raises(ValueError, match="failed requests"):
        score_record(metadata, timeline, timeline, {"status": "failed"})


@pytest.mark.parametrize(
    "prefix",
    [
        "https://internal/container/path",
        "az://user:synthetic@internal/container/path",
        "az://internal/container/path?sig=SYNTHETIC",
        "az://internal/container/path#fragment",
        "az://internal/container/path?",
        "az://internal/container/%3Fsig",
        "az://internal",
    ],
)
def test_prepare_rejects_credential_prefix_before_io(tmp_path, prefix):
    from scripts.dais2.prepare_testsets import prepare

    with pytest.raises(ValueError, match="credential-free"):
        prepare(tmp_path / "missing", tmp_path / "output", prefix)
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    "row",
    [
        "SPEAKER clip 2 0 1 <NA> <NA> alice <NA> <NA>\n",
        "SPEAKER clip 1 -1 1 <NA> <NA> alice <NA> <NA>\n",
        "SPEAKER clip 1 0 0 <NA> <NA> alice <NA> <NA>\n",
        "SPEAKER clip 1 0 nan <NA> <NA> alice <NA> <NA>\n",
    ],
)
def test_invalid_rttm_is_rejected(tmp_path, row):
    source = tmp_path / "invalid.rttm"
    source.write_text(row)
    with pytest.raises(ValueError):
        read_rttm(source)


def test_duplicate_and_missing_ids_rejected(tmp_path):
    source = tmp_path / "duplicate.jsonl"
    write_jsonl(source, [{"id": "clip"}, {"id": "clip"}])
    with pytest.raises(ValueError, match="duplicate"):
        read_records(source)
    reference = tmp_path / "reference.jsonl"
    hypothesis = tmp_path / "hypothesis.jsonl"
    write_jsonl(reference, [{"id": "clip", "language": "en", "duration_s": 2}])
    write_jsonl(hypothesis, [{"id": "another", "status": "ok"}])
    with pytest.raises(ValueError, match="IDs must match"):
        score_files(reference, source, hypothesis, source)


@pytest.mark.parametrize(
    "language,text,metric",
    [
        ("zh", {"alice": "你好世界", "bob": "今天很好"}, "cpcer"),
        ("ja", {"alice": "こんにちは", "bob": "おはよう"}, "cpcer"),
        ("ko", {"alice": "안녕하세요", "bob": "좋은 아침"}, "cpcer"),
        ("th", {"alice": "สวัสดี", "bob": "ขอบคุณ"}, "cpcer"),
        ("vi", {"alice": "xin chào", "bob": "cảm ơn"}, "cpser"),
    ],
)
def test_primary_text_units(language, text, metric):
    from dai_asr_i18n.scoring.diarization import DiarizationSegment

    segments = [DiarizationSegment("alice", 0, 1), DiarizationSegment("bob", 1, 2)]
    result = score_record(
        {"id": "clip", "language": language, "duration_s": 3, "text_by_speaker": text},
        segments,
        segments,
        {"id": "clip", "status": "ok", "text_by_speaker": text},
    )
    assert result["metrics"][metric]["value"] == 0
    assert "cpwer" not in result["metrics"]


def test_der_aggregation_uses_speaker_time():
    rows = [
        {"metrics": {"der_forced": {"numerator": 1, "denominator": 2}}},
        {"metrics": {"der_forced": {"numerator": 0, "denominator": 8}}},
    ]
    assert aggregate(rows)["der_forced"]["value"] == 0.1


def test_adapter_matches_direct_official_der_and_score_sample():
    from dai_asr_i18n.evaluation.references import BenchmarkReference
    from dai_asr_i18n.evaluation.scoring import score_sample
    from dai_asr_i18n.scoring.diarization import DiarizationSegment, der

    reference = [DiarizationSegment("alice", 0, 2), DiarizationSegment("bob", 1, 3)]
    hypothesis = [DiarizationSegment("first", 0, 1.8), DiarizationSegment("second", 1.2, 3)]
    text = {"alice": "hello world", "bob": "good morning"}
    hyp_text = {"first": "hello world", "second": "good evening"}
    metadata = {"id": "clip", "language": "en", "duration_s": 4, "text_by_speaker": text}
    result = score_record(metadata, reference, hypothesis, {"status": "ok", "text_by_speaker": hyp_text})
    for collar, key in ((0, "der_forced"), (0.25, "der_forced_c25")):
        direct = der(reference, hypothesis, collar_s=collar, evaluation_duration_s=4)
        assert result["metrics"][key]["value"] == pytest.approx(direct.numerator / direct.denominator)
    benchmark = BenchmarkReference("en", text, "", tuple(reference), tuple(reference), 4, 0)
    blob = {
        "verbatim": {
            "segments": [
                {
                    "speaker_external_id": segment.speaker,
                    "start_ms": 1000 * segment.start_s,
                    "end_ms": 1000 * segment.end_s,
                    "text": hyp_text[segment.speaker],
                }
                for segment in hypothesis
            ]
        }
    }
    full = score_sample(benchmark, blob, condition="mono", transcribes=True, diarizes=True)
    assert result["metrics"]["cpwer"]["value"] == full["metrics"]["cpwer"]["value"]


@pytest.mark.parametrize(
    "language,first,second,metric",
    [
        ("en", "hello world", "good morning", "cpwer"),
        ("zh", "你好世界", "今天很好", "cpcer"),
        ("ja", "こんにちは", "おはよう", "cpcer"),
        ("ko", "안녕하세요", "좋은 아침", "cpcer"),
        ("th", "สวัสดี", "ขอบคุณ", "cpcer"),
        ("vi", "xin chào", "cảm ơn", "cpser"),
    ],
)
@pytest.mark.parametrize("insertions", [False, True])
def test_nonzero_multilingual_text_matches_official(language, first, second, metric, insertions):
    from dai_asr_i18n.evaluation.references import BenchmarkReference
    from dai_asr_i18n.evaluation.scoring import score_sample
    from dai_asr_i18n.scoring.diarization import DiarizationSegment

    segments = (DiarizationSegment("alice", 0, 1), DiarizationSegment("bob", 1, 2))
    texts = {"alice": first, "bob": second}
    hypothesis = {"alice": "replacement", "bob": second}
    if insertions:
        hypothesis = {speaker: (text + " ") * 20 for speaker, text in texts.items()}
    metadata = {"id": "clip", "language": language, "duration_s": 3, "text_by_speaker": texts}
    adapted = score_record(metadata, segments, segments, {"status": "ok", "text_by_speaker": hypothesis})
    reference = BenchmarkReference(language, texts, "", segments, segments, 3, 0)
    blob = {
        "verbatim": {
            "segments": [
                {
                    "speaker_external_id": segment.speaker,
                    "start_ms": segment.start_s * 1000,
                    "end_ms": segment.end_s * 1000,
                    "text": hypothesis[segment.speaker],
                }
                for segment in segments
            ]
        }
    }
    direct = score_sample(reference, blob, condition="mono", transcribes=True, diarizes=True)
    for field in ("value", "numerator", "denominator", "numerator_uncapped"):
        assert adapted["metrics"][metric].get(field) == direct["metrics"][metric].get(field)
    assert adapted["metrics"][metric]["value"] > 0
    if insertions:
        assert adapted["metrics"][metric]["value"] == 1
        assert adapted["metrics"][metric]["numerator_uncapped"] > adapted["metrics"][metric]["denominator"]


def test_reference_sidecar_rttm_mismatch_rejected():
    from dai_asr_i18n.scoring.diarization import DiarizationSegment

    metadata = {
        "id": "clip",
        "language": "en",
        "duration_s": 2,
        "forced_segments": [{"speaker": "alice", "start_s": 0, "end_s": 1}],
    }
    reference = [DiarizationSegment("alice", 0, 1.1)]
    with pytest.raises(ValueError, match="forced_segments"):
        score_record(metadata, reference, reference, {"status": "ok"})


@pytest.mark.parametrize("actual", [None, "0" * 40])
def test_provenance_never_substitutes_expected_commit(monkeypatch, actual):
    from types import SimpleNamespace

    from scripts.dais2.score_rttm import toolkit_provenance

    distribution = SimpleNamespace(
        version="2.2.0",
        read_text=lambda name: json.dumps({"vcs_info": {"commit_id": actual}}) if actual else None,
    )
    monkeypatch.setattr("importlib.metadata.distribution", lambda name: distribution)
    if actual:
        with pytest.raises(ValueError, match="commit mismatch"):
            toolkit_provenance()
    else:
        provenance = toolkit_provenance()
        assert provenance["actual_commit"] is None
        assert provenance["commit_verification"] == "unverified"
