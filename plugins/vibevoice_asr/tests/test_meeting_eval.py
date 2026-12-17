import json
import os
from pathlib import Path

import pytest

meeteval = pytest.importorskip("meeteval")

from vibevoice_asr import meeting_eval as me  # noqa: E402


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


def test_perfect_hypothesis_scores_zero_with_permuted_speaker_labels():
    details = [
        row("m1", [seg(0.0, 2.0, 7, "Hello there."), seg(2.5, 4.0, 3, "General Kenobi!"), seg(4, 5, None, "[Silence]")]),
        row("m2", [seg(0.0, 1.0, 0, "one two")]),
    ]
    hyp, audit = me.hypothesis_seglst(details, simple_normalize)
    assert all(a["parse_failure"] is None for a in audit.values())
    ref = me.normalize_reference(REFERENCE, simple_normalize)
    scores = me.score_wer(ref, hyp, ["m1", "m2"])
    for name, per_session in scores.items():
        assert me._aggregate(per_session).error_rate == 0, name


def test_speaker_swap_hurts_cpwer_not_wer():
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


def test_tcpwer_penalizes_time_shift_beyond_collar_only():
    details = [
        row("m1", [seg(10.0, 12.0, 1, "hello there"), seg(2.5, 4.0, 2, "general kenobi")]),
        row("m2", [seg(0.0, 1.0, 0, "one two")]),
    ]
    hyp, _ = me.hypothesis_seglst(details, simple_normalize)
    scores = me.score_wer(me.normalize_reference(REFERENCE, simple_normalize), hyp, ["m1", "m2"])
    assert me._aggregate(scores["cpwer"]).error_rate == 0
    assert me._aggregate(scores["tcpwer_collar5"]).errors == 4  # 2 deletions + 2 insertions


def test_unparsable_and_unassigned_outputs_are_kept_not_dropped():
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


def test_truncated_generation_keeps_emitted_words():
    raw = json.dumps([seg(0.0, 2.0, 1, "hello there")])[:-1] + ', {"Start": 2.5, "End": 4.0, "Speaker": 2, "Content": "general'
    hyp, audit = me.hypothesis_seglst([{"id": "m1", "raw_response": raw, "truncated": True}], simple_normalize)
    assert audit["m1"]["truncated"] and audit["m1"]["parse_failure"] is None
    assert [s["words"] for s in hyp] == ["hello there", "general"]


def test_der_and_cli_end_to_end(tmp_path):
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
            f"SPEAKER {s['session_id']} 1 {s['start_time']:.3f} {s['end_time'] - s['start_time']:.3f} <NA> <NA> {s['speaker']} <NA> <NA>\n"
            for s in REFERENCE
        )
    )
    uem = tmp_path / "ref.uem"
    uem.write_text("m1 1 0.000 5.000\nm2 1 0.000 5.000\n")
    out = tmp_path / "out"
    me.main(
        [
            "--details", str(details), "--reference-seglst", str(ref), "--reference-rttm", str(rttm),
            "--uem", str(uem), "--language", "en", "--qwen-eval-dir", qwen_dir, "--output-dir", str(out),
        ]
    )
    summary = json.loads((out / "summary.json").read_text())
    assert summary["wer"] == summary["cpwer"] == summary["tcpwer_collar5"] == 0
    assert summary["der_collar0_all"] == 0


def test_qwen_chinese_normalizer_is_character_level():
    qwen_dir = os.environ.get("QWEN2_AUDIO_EVAL_DIR")
    if not qwen_dir:
        pytest.skip("QWEN2_AUDIO_EVAL_DIR not set")
    normalize = me.QwenNormalizer(Path(qwen_dir), "zh", True)
    assert normalize("你好，世界！") == list("你好世界")
    en = me.QwenNormalizer(Path(qwen_dir), "en", False)
    assert en("Hello, Mr. Smith! It's 20 percent.") == en("hello mister smith it is 20%")


def test_truncation_inside_final_object_drops_only_that_object():
    raw = json.dumps([seg(0.0, 2.0, 1, "hello there")])[:-1] + ', {"Start": 2.5, "End": 4'
    hyp, audit = me.hypothesis_seglst([{"id": "m1", "raw_response": raw, "truncated": True}], simple_normalize)
    assert audit["m1"]["parse_failure"] is None and audit["m1"]["parse_recovery"]
    assert [s["words"] for s in hyp] == ["hello there"]


def test_der_session_without_hypothesis_speech_is_full_miss(tmp_path, monkeypatch):
    pytest.importorskip("meeteval.der")
    import logging

    # MeetEval 0.4.3 logs the RTTM ID mismatch with a malformed format call.
    monkeypatch.setattr(logging, "raiseExceptions", False)
    ref = tmp_path / "ref.rttm"
    ref.write_text(
        "SPEAKER m1 1 0.000 2.000 <NA> <NA> A <NA> <NA>\n"
        "SPEAKER m2 1 0.000 3.000 <NA> <NA> B <NA> <NA>\n"
    )
    hyp = tmp_path / "hyp.rttm"
    hyp.write_text("SPEAKER m1 1 0.000 2.000 <NA> <NA> x <NA> <NA>\n")
    uem = tmp_path / "ref.uem"
    uem.write_text("m1 1 0.000 5.000\nm2 1 0.000 5.000\n")
    der = me.score_der(ref, hyp, uem, ["m1", "m2"])["collar0_all"]
    assert der["per_session"]["m2"]["missed_speaker_time"] == der["per_session"]["m2"]["scored_speaker_time"] == 3
    assert abs(der["aggregate"]["error_rate"] - 3 / 5) < 1e-9


def test_lenient_parse_recovers_only_complete_objects(monkeypatch):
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
