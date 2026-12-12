"""Diarization scoring: MeetEval wrappers, strict DER, RL scorer, frame breakdown, B0 regression.

The MeetEval / DER cases are ported from ``plugins/vibevoice_asr/tests/test_meeting_eval.py`` and
``test_der.py`` (``exp/base-model-compare``). ``test_b0_davidai_regression`` reproduces the
protocol B0 DavidAI numbers when ``ASR_ANALYSIS_B0_DIR`` points to a local copy of
``az://orngwus2cresco/data/boren/data/verl/vibevoice_asr/b0-error-analysis/scores/b0-hf-fa2-b1-loop-mean-s0-20261210-r3/``
(internal data, never committed to this public repository).
"""

import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

from recipe.phimm.analysis._io import MissingDependencyError
from recipe.phimm.analysis.diar import der as strict_der
from recipe.phimm.analysis.diar import error_breakdown as eb
from recipe.phimm.analysis.diar import meeting_eval as me
from recipe.phimm.analysis.diar import rl_scorer

requires_meeteval = pytest.mark.skipif(
    importlib.util.find_spec("meeteval") is None, reason="meeteval not installed (uv pip install meeteval==0.4.3)"
)


def simple_normalize(text):
    return [w.strip(".,?!").lower() for w in text.split() if w.strip(".,?!")]


def row(session, segments, **extra):
    return {"id": session, "raw_response": json.dumps(segments), **extra}


def seg(start, end, speaker, text):
    data = {"Start": start, "End": end, "Content": text}
    if speaker is not None:
        data["Speaker"] = speaker
    return data


REFERENCE = [
    {"session_id": "m1", "speaker": "A", "start_time": 0.0, "end_time": 2.0, "words": "hello there"},
    {"session_id": "m1", "speaker": "B", "start_time": 2.5, "end_time": 4.0, "words": "general kenobi"},
    {"session_id": "m2", "speaker": "C", "start_time": 0.0, "end_time": 1.0, "words": "one two"},
]


@requires_meeteval
def test_meeting_eval_perfect_hypothesis_scores_zero_with_permuted_speaker_labels():
    details = [
        row(
            "m1", [seg(0.0, 2.0, 7, "Hello there."), seg(2.5, 4.0, 3, "General Kenobi!"), seg(4, 5, None, "[Silence]")]
        ),
        row("m2", [seg(0.0, 1.0, 0, "one two")]),
    ]
    hyp, audit = me.hypothesis_seglst(details, simple_normalize)
    assert all(a["parse_failure"] is None for a in audit.values())
    ref = me.normalize_reference(REFERENCE, simple_normalize)
    scores = me.score_wer(ref, hyp, ["m1", "m2"])
    for name, per_session in scores.items():
        assert me._aggregate(per_session).error_rate == 0, name


@requires_meeteval
def test_meeting_eval_speaker_swap_hurts_cpwer_not_wer():
    # Both utterances attributed to one speaker: WER is perfect, cpWER is not.
    details = [
        row("m1", [seg(0.0, 2.0, 1, "hello there"), seg(2.5, 4.0, 1, "general kenobi")]),
        row("m2", [seg(0.0, 1.0, 0, "one two")]),
    ]
    hyp, _ = me.hypothesis_seglst(details, simple_normalize)
    scores = me.score_wer(me.normalize_reference(REFERENCE, simple_normalize), hyp, ["m1", "m2"])
    assert me._aggregate(scores["wer"]).error_rate == 0
    assert me._aggregate(scores["orcwer_greedy"]).error_rate == 0
    cp = me._aggregate(scores["cpwer"])
    assert cp.errors == 4 and cp.length == 6  # B deleted, its words inserted on A


@requires_meeteval
def test_meeting_eval_tcpwer_penalizes_time_shift_beyond_collar_only():
    details = [
        row("m1", [seg(10.0, 12.0, 1, "hello there"), seg(2.5, 4.0, 2, "general kenobi")]),
        row("m2", [seg(0.0, 1.0, 0, "one two")]),
    ]
    hyp, _ = me.hypothesis_seglst(details, simple_normalize)
    scores = me.score_wer(me.normalize_reference(REFERENCE, simple_normalize), hyp, ["m1", "m2"])
    assert me._aggregate(scores["cpwer"]).error_rate == 0
    assert me._aggregate(scores["tcpwer_collar5"]).errors == 4  # 2 deletions + 2 insertions


@requires_meeteval
def test_meeting_eval_unparsable_and_unassigned_outputs_are_kept_not_dropped():
    details = [
        {"id": "m1", "raw_response": "not json"},
        row("m2", [seg(0.0, 1.0, None, "one two")]),
    ]
    hyp, audit = me.hypothesis_seglst(details, simple_normalize)
    assert audit["m1"]["parse_failure"]
    assert audit["m2"]["unassigned_speech_segments"] == 1
    assert hyp[0]["speaker"] == me.UNASSIGNED_SPEAKER
    scores = me.score_wer(me.normalize_reference(REFERENCE, simple_normalize), hyp, ["m1", "m2"])
    cp = me._aggregate(scores["cpwer"])
    assert cp.length == 6 and cp.errors == 4  # m1 fully deleted, m2 correct
    # DER abstains on unassigned speech and emits nothing for unparsable rows.
    assert me.hypothesis_rttm_lines(details) == []


def test_meeting_eval_truncated_generation_keeps_emitted_words():
    raw = (
        json.dumps([seg(0.0, 2.0, 1, "hello there")])[:-1]
        + ', {"Start": 2.5, "End": 4.0, "Speaker": 2, "Content": "general'
    )
    hyp, audit = me.hypothesis_seglst([{"id": "m1", "raw_response": raw, "truncated": True}], simple_normalize)
    assert audit["m1"]["truncated"] and audit["m1"]["parse_failure"] is None
    assert [s["words"] for s in hyp] == ["hello there", "general"]


@requires_meeteval
def test_meeting_eval_der_and_cli_end_to_end(tmp_path):
    qwen_dir = os.environ.get("QWEN2_AUDIO_EVAL_DIR")
    if not qwen_dir:
        pytest.skip("QWEN2_AUDIO_EVAL_DIR not set")
    details = tmp_path / "details.jsonl"
    details.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                row("m1", [seg(0.0, 2.0, 1, "Hello, there!"), seg(2.5, 4.0, 2, "General Kenobi.")]),
                row("m2", [seg(0.0, 1.0, 0, "one two")]),
            ]
        )
    )
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps(REFERENCE))
    rttm = tmp_path / "ref.rttm"
    rttm.write_text(
        "".join(
            f"SPEAKER {s['session_id']} 1 {s['start_time']:.3f} {s['end_time'] - s['start_time']:.3f} "
            f"<NA> <NA> {s['speaker']} <NA> <NA>\n"
            for s in REFERENCE
        )
    )
    uem = tmp_path / "ref.uem"
    uem.write_text("m1 1 0.000 5.000\nm2 1 0.000 5.000\n")
    out = tmp_path / "out"
    me.main(
        [
            "--details",
            str(details),
            "--reference-seglst",
            str(ref),
            "--reference-rttm",
            str(rttm),
            "--uem",
            str(uem),
            "--language",
            "en",
            "--qwen-eval-dir",
            qwen_dir,
            "--output-dir",
            str(out),
        ]
    )
    summary = json.loads((out / "summary.json").read_text())
    assert summary["wer"] == summary["cpwer"] == summary["tcpwer_collar5"] == 0
    assert summary["der_collar0_all"] == 0


def test_meeting_eval_qwen_chinese_normalizer_is_character_level():
    qwen_dir = os.environ.get("QWEN2_AUDIO_EVAL_DIR")
    if not qwen_dir:
        pytest.skip("QWEN2_AUDIO_EVAL_DIR not set")
    normalize = me.QwenNormalizer(Path(qwen_dir), "zh", True)
    assert normalize("你好，世界！") == list("你好世界")
    en = me.QwenNormalizer(Path(qwen_dir), "en", False)
    assert en("Hello, Mr. Smith! It's 20 percent.") == en("hello mister smith it is 20%")


def test_meeting_eval_truncation_inside_final_object_drops_only_that_object():
    raw = json.dumps([seg(0.0, 2.0, 1, "hello there")])[:-1] + ', {"Start": 2.5, "End": 4'
    hyp, audit = me.hypothesis_seglst([{"id": "m1", "raw_response": raw, "truncated": True}], simple_normalize)
    assert audit["m1"]["parse_failure"] is None and audit["m1"]["parse_recovery"]
    assert [s["words"] for s in hyp] == ["hello there"]


@requires_meeteval
def test_meeting_eval_der_session_without_hypothesis_speech_is_full_miss(tmp_path, monkeypatch):
    pytest.importorskip("meeteval.der")
    import logging

    # MeetEval 0.4.3 logs the RTTM ID mismatch with a malformed format call.
    monkeypatch.setattr(logging, "raiseExceptions", False)
    ref = tmp_path / "ref.rttm"
    ref.write_text("SPEAKER m1 1 0.000 2.000 <NA> <NA> A <NA> <NA>\nSPEAKER m2 1 0.000 3.000 <NA> <NA> B <NA> <NA>\n")
    hyp = tmp_path / "hyp.rttm"
    hyp.write_text("SPEAKER m1 1 0.000 2.000 <NA> <NA> x <NA> <NA>\n")
    uem = tmp_path / "ref.uem"
    uem.write_text("m1 1 0.000 5.000\nm2 1 0.000 5.000\n")
    der = me.score_der(ref, hyp, uem, ["m1", "m2"])["collar0_all"]
    assert der["per_session"]["m2"]["missed_speaker_time"] == der["per_session"]["m2"]["scored_speaker_time"] == 3
    assert abs(der["aggregate"]["error_rate"] - 3 / 5) < 1e-9


def test_meeting_eval_lenient_parse_recovers_only_complete_objects(monkeypatch):
    raw = (
        'assistant\n[{"Start":0,"End":1,"Speaker":0,"Content":"hello there"},'
        '{"Start":1,"End":2,"Speaker":1,"Content":"general"{"Start":2,"End":3,"Speaker":1,"Content":"kenobi"},'
        '{"Start":3,","End":4,"Speaker":0,"Content":"bad"},{"Start":4,"End":5,"Content":"[Silence]"}]'
    )
    row = {"id": "m1", "raw_response": raw}
    monkeypatch.setattr(me, "LENIENT", False)
    assert me.parse_row(row)[0] == []
    monkeypatch.setattr(me, "LENIENT", True)
    segments, note = me.parse_row(row)
    assert [s["text"] for s in segments] == ["hello there", "kenobi", "[Silence]"]
    assert segments[0]["speaker"] == "0" and segments[2]["speaker"] is None
    assert note.startswith("lenient: 3 segments")


def prediction(recording="meeting", **changes):
    data = {
        "id": recording,
        "truncated": False,
        "segments": [{"start_s": 1.0, "end_s": 3.0, "speaker": "2", "text": "hello"}],
    }
    data.update(changes)
    return data


def test_der_exact_coverage_and_truncation_rules():
    with pytest.raises(ValueError, match="every reference"):
        strict_der.hypothesis_rttm([prediction()], {"meeting", "missing"})
    with pytest.raises(ValueError, match="Truncated"):
        strict_der.hypothesis_rttm([prediction(truncated=True)], {"meeting"})
    assert "meeting 1 1.000000 2.000000" in strict_der.hypothesis_rttm(
        [prediction(truncated=True)], {"meeting"}, allow_truncated=True
    )


def test_der_unintelligible_is_speech_and_events_excluded():
    data = prediction()
    data["segments"] += [
        {"start_s": 2.0, "end_s": 4.0, "speaker": "1", "text": "[Unintelligible Speech]"},
        {"start_s": 4.0, "end_s": 5.0, "speaker": None, "text": "[Noise]"},
    ]
    lines = strict_der.hypothesis_rttm([data], {"meeting"}).splitlines()
    assert len(lines) == 2 and "2.000000 2.000000 <NA> <NA> 1" in lines[1]
    data["segments"].append({"start_s": 6.0, "end_s": 7.0, "speaker": None, "text": "words"})
    with pytest.raises(ValueError, match="speech speaker"):
        strict_der.hypothesis_rttm([data], {"meeting"})
    assert "6.000000" not in strict_der.hypothesis_rttm([data], {"meeting"}, allow_unassigned_speech=True)


def test_missing_meeteval_raises_clear_error(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "meeteval", None)  # makes "import meeteval" fail
    with pytest.raises(MissingDependencyError, match="meeteval==0.4.3"):
        strict_der.main(["--details", "d", "--reference", "r", "--uem", "u", "--output-dir", str(tmp_path / "o")])


def test_missing_qwen_eval_dir_raises_clear_error(tmp_path, monkeypatch):
    for name in ("whisper_normalizer", "whisper_normalizer.english", "cn_tn", "evaluate_tokenizer"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(MissingDependencyError, match="qwen-eval-dir"):
        me.QwenNormalizer(tmp_path, "en", False)


def test_rl_measure_der_hand_example():
    ref = [{"speaker": "A", "start_s": 0.0, "end_s": 4.0}, {"speaker": "B", "start_s": 3.0, "end_s": 6.0}]
    hyp = [{"speaker": "x", "start_s": 0.0, "end_s": 3.0}, {"speaker": "y", "start_s": 3.0, "end_s": 8.0}]
    d = rl_scorer.measure_der(ref, hyp, evaluation_duration_s=10.0)
    # ref time 7 s; 3-4 s overlap has one hyp speaker -> 1 s miss; 6-8 s -> 2 s FA; 3-4 s y vs A -> 0 conf.
    assert d["der_n_ref"] == pytest.approx(7.0)
    assert (d["der_n_miss"], d["der_n_fa"], d["der_n_confusion"]) == pytest.approx((1.0, 2.0, 0.0))


def test_rl_wder_and_invalid_output():
    norm = rl_scorer.english_normalizer("upstream")
    ref_words = [{"speaker": "A", "text": "hello there"}, {"speaker": "B", "text": "general kenobi"}]
    assert (
        rl_scorer.measure_wder(ref_words, [{"speaker": "1", "text": "hello there general kenobi"}], normalize=norm)[
            "wder_n_err"
        ]
        == 2
    )
    info = {
        "evaluation_duration_s": 5.0,
        "reference_segments": [{"speaker": "A", "start_s": 0.0, "end_s": 2.0}],
        "reference_words": [{"speaker": "A", "text": "hello"}],
    }
    bad = rl_scorer.diarization_reward("not json", "hello", extra_info=info, normalize=norm)
    assert bad["invalid_output"] == 1 and bad["der_n_miss"] == pytest.approx(2.0) and bad["n_err"] == 1
    good = rl_scorer.diarization_reward(
        '[{"Start": 0, "End": 2, "Speaker": 0, "Content": "hello"}]', "hello", extra_info=info, normalize=norm
    )
    assert good["invalid_output"] == 0 and good["der"] == 0 and good["wer"] == 0
    with pytest.raises(ValueError):
        rl_scorer.english_normalizer("other")


def _write(path, text):
    path.write_text(text)
    return path


def test_error_breakdown_frames_and_buckets(tmp_path):
    ref = _write(
        tmp_path / "ref.rttm",
        "SPEAKER s1 1 0.00 4.00 <NA> <NA> A <NA> <NA>\nSPEAKER s1 1 3.00 3.00 <NA> <NA> B <NA> <NA>\n",
    )
    hyp = _write(
        tmp_path / "hyp.rttm",
        "SPEAKER s1 1 0.00 3.00 <NA> <NA> x <NA> <NA>\nSPEAKER s1 1 3.00 5.00 <NA> <NA> y <NA> <NA>\n",
    )
    uem = _write(tmp_path / "ref.uem", "s1 1 0.000 10.000\n")
    eb.main(
        [
            "--reference-rttm",
            str(ref),
            "--hypothesis-rttm",
            str(hyp),
            "--uem",
            str(uem),
            "--window",
            "5",
            "--out-dir",
            str(tmp_path / "o"),
        ]
    )
    summary = json.loads((tmp_path / "o" / "summary.json").read_text())
    frame = summary["frame_c0_all"]
    assert (frame["miss"], frame["fa"], frame["conf"]) == pytest.approx((100 / 7, 200 / 7, 0.0))
    assert summary["miss_floor"]["overlap_floor_pct"] == pytest.approx(100 / 7)
    assert summary["miss_floor"]["miss_in_overlap_frames_pct"] == pytest.approx(100 / 7)
    assert set(summary["window_overlap_buckets"]) == {"0", "10-30%"}
    assert summary["speaker_count"]["correct"]["sessions"] == 1
    rows = list(csv.DictReader((tmp_path / "o" / "fa_intervals.csv").open()))
    assert len(rows) == 1 and float(rows[0]["fa_s"]) == pytest.approx(2.0)


@requires_meeteval
def test_davidai_score_end_to_end(tmp_path):
    from recipe.phimm.analysis.diar import davidai_score

    manifest = tmp_path / "m.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "id": "s1",
                "text": "hello there general kenobi",
                "evaluation_duration_s": 6.0,
                "reference_segments": [
                    {"speaker": "A", "start_s": 0.0, "end_s": 2.0},
                    {"speaker": "B", "start_s": 3.0, "end_s": 5.0},
                ],
                "speaker_count_segments": [],
                "reference_words": [
                    {"speaker": "A", "text": "hello there"},
                    {"speaker": "B", "text": "general kenobi"},
                ],
            }
        )
        + "\n"
    )
    details = tmp_path / "d.jsonl"
    details.write_text(
        json.dumps(
            {
                "id": "s1",
                "raw_response": json.dumps(
                    [
                        {"Start": 0, "End": 2, "Speaker": 1, "Content": "hello there"},
                        {"Start": 3, "End": 5, "Speaker": 2, "Content": "general kenobi"},
                    ]
                ),
            }
        )
        + "\n"
    )
    davidai_score.main(["--manifest", str(manifest), "--out-dir", str(tmp_path / "o"), f"sys=details:{details}"])
    scores = json.loads((tmp_path / "o" / "scores.json").read_text())["sys"]
    assert scores["rl_scorer"]["DER"] == 0 and scores["rl_scorer"]["WER"] == 0 and scores["rl_scorer"]["WDER"] == 0
    assert scores["meeteval_der"]["collar0.25_nooverlap"]["DER"] == 0
    assert scores["meeteval_wer"]["cpwer"] == 0
    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps(
            {
                "id": "s1",
                "evaluation_duration_s": 1,
                "reference_segments": "[]",
                "speaker_count_segments": "[]",
                "reference_words": "[]",
            }
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="'text'"):
        davidai_score.load_manifest(bad)


B0_DIR = os.environ.get("ASR_ANALYSIS_B0_DIR")


@requires_meeteval
@pytest.mark.skipif(not B0_DIR, reason="ASR_ANALYSIS_B0_DIR not set (internal B0 DavidAI scores)")
def test_b0_davidai_regression(tmp_path):
    """Protocol B0, DavidAI, seed 0: DER c0.25 no-overlap 9.51, c0 all 36.55; RL WER 11.05 / WDER 0.96."""
    from recipe.phimm.analysis.diar import davidai_score

    root = Path(B0_DIR)
    published = json.loads((root / "davidai-test" / "scores.json").read_text())
    me.LENIENT = True
    details = [json.loads(line) for line in (root / "davidai-test.details.jsonl").open()]
    assert "".join(me.hypothesis_rttm_lines(details)) == (root / "davidai-test" / "hypothesis.rttm").read_text()
    der = me.score_der(
        root / "davidai-rl" / "b0.ref.rttm",
        root / "davidai-test" / "hypothesis.rttm",
        root / "davidai-rl" / "b0.ref.uem",
        published["sessions"],
    )
    assert der == published["der"]
    assert round(100 * der["collar0.25_nooverlap"]["aggregate"]["error_rate"], 2) == 9.51
    davidai_score.main(
        [
            "--official-inputs",
            str(root / "davidai-rl" / "official_inputs.json"),
            "--out-dir",
            str(tmp_path / "rl"),
            f"b0=details:{root / 'davidai-test.details.jsonl'}",
        ]
    )
    new = json.loads((tmp_path / "rl" / "scores.json").read_text())["b0"]
    old = json.loads((root / "davidai-rl" / "scores.json").read_text())["b0"]
    assert new["rl_scorer"]["counts"] == old["rl_scorer"]["counts"]
    assert new["meeteval_der"] == old["meeteval_der"] and new["meeteval_wer"] == old["meeteval_wer"]
    assert round(new["rl_scorer"]["WER"], 2) == 11.05 and round(new["rl_scorer"]["WDER"], 2) == 0.96


PREPARED_DIR = os.environ.get("ASR_ANALYSIS_PREPARED_DIR")


@requires_meeteval
@pytest.mark.skipif(
    not (B0_DIR and PREPARED_DIR and os.environ.get("QWEN2_AUDIO_EVAL_DIR")),
    reason="needs ASR_ANALYSIS_B0_DIR (with ami-ihm), ASR_ANALYSIS_PREPARED_DIR, QWEN2_AUDIO_EVAL_DIR",
)
def test_b0_ami_ihm_meeting_eval_cli_regression(tmp_path):
    """Protocol B0 AMI-IHM seed 0 end to end: DER c0.25 no-overlap 11.53, cpWER 24.83 (identical scores.json)."""
    root, prepared = Path(B0_DIR), Path(PREPARED_DIR) / "ami-ihm"
    me.main([
        "--details", str(root / "ami-ihm.details.jsonl"), "--reference-seglst", str(prepared / "reference.seglst.json"),
        "--reference-rttm", str(prepared / "reference.rttm"), "--uem", str(prepared / "reference.uem"),
        "--language", "en", "--lenient-parse", "--qwen-eval-dir", os.environ["QWEN2_AUDIO_EVAL_DIR"],
        "--output-dir", str(tmp_path / "out"),
    ])  # fmt: skip
    new = json.loads((tmp_path / "out" / "scores.json").read_text())
    old = json.loads((root / "ami-ihm" / "scores.json").read_text())
    assert new["metrics"] == old["metrics"] and new["der"] == old["der"] and new["audit"] == old["audit"]
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["der_collar0.25_nooverlap"] == 11.53 and summary["cpwer"] == 24.83
