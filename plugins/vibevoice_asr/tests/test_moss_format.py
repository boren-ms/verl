import json

import numpy as np
import pytest

from vibevoice_asr import meeting_eval
from vibevoice_asr.moss.convert import convert_row
from vibevoice_asr.moss.format import (
    Segment,
    clean_text,
    has_loop,
    merge_windows,
    parse_moss,
    to_vibevoice_json,
    window_plan,
)
from vibevoice_asr.moss.speaker_link import constrained_ahc, subtract

RAW = "[0.12][S01] Mm hmm, mm hmm.[1.32][1.58][S02] Empathizing with them.[2.76][3.07][S01] Yeah.[3.54]"


def test_parse_basic_and_scorer_roundtrip():
    segs = parse_moss(RAW)
    assert segs == [
        Segment(0.12, 1.32, "S01", "Mm hmm, mm hmm."),
        Segment(1.58, 2.76, "S02", "Empathizing with them."),
        Segment(3.07, 3.54, "S01", "Yeah."),
    ]
    parsed, failure = meeting_eval.parse_row({"id": "x", "raw_response": to_vibevoice_json(segs), "truncated": False})
    assert failure is None
    assert [(p["start_s"], p["end_s"], p["speaker"], p["text"]) for p in parsed] == [
        (s.start, s.end, s.speaker, s.text) for s in segs
    ]


def test_chinese_overlap_kept():
    raw = "[19.92][S01]或者你开着别人家车过来。[24.75][23.32][S02]对。[23.75]"
    segs = parse_moss(raw)
    assert [(s.start, s.end, s.speaker) for s in segs] == [(19.92, 24.75, "S01"), (23.32, 23.75, "S02")]
    assert json.loads(to_vibevoice_json(segs))[1] == {"Start": 23.32, "End": 23.75, "Speaker": "S02", "Content": "对。"}


def test_truncated_trailing_segment_dropped():
    segs = parse_moss(RAW + "[4.0][S02] this was cut by the tok")
    assert len(segs) == 3 and segs[-1].text == "Yeah."
    assert len(parse_moss(RAW + "[4.0][S0")) == 3


def test_event_tags_removed_and_event_only_segment_dropped():
    assert clean_text("[laughter] so <|noise|> yes [笑声]") == "so yes"
    segs = parse_moss("[0.0][S01][laughter][1.0][1.0][S02]ok [noise] fine[2.0]")
    assert segs == [Segment(1.0, 2.0, "S02", "ok fine")]


def test_offset_prefix_and_merge():
    w0 = {"index": 0, "offset": 0.0, "raw": "[1.0][S01]a[2.0][3.0][S02]b[4.0]"}
    w1 = {"index": 1, "offset": 90.0, "raw": "[0.5][S01]c[1.5]"}
    m1 = merge_windows([w1, w0])
    assert [(s.start, s.end, s.speaker, s.text) for s in m1] == [
        (1.0, 2.0, "w000_S01", "a"),
        (3.0, 4.0, "w000_S02", "b"),
        (90.5, 91.5, "w001_S01", "c"),
    ]
    m2 = merge_windows([w0, w1], {"w000_S01": "spk00", "w000_S02": "spk01", "w001_S01": "spk01"})
    assert [s.speaker for s in m2] == ["spk00", "spk01", "spk01"]
    with pytest.raises(KeyError):
        merge_windows([w0, w1], {"w000_S01": "spk00"})


def test_window_plan():
    assert window_plan(200.0, 90) == [(0.0, 90.0), (90.0, 90.0), (180.0, 20.0)]
    assert window_plan(90.0, 90) == [(0.0, 90.0)]
    plan = window_plan(2393.927, 90)
    assert abs(sum(length for _, length in plan) - 2393.927) < 1e-6


def test_loop_detector():
    assert not has_loop(RAW * 3)
    looping = "[0.0][S01]" + "我们今天讨论一下这个问题，" * 30 + "[60.0]"
    assert has_loop(looping)


def _raw_row(window_seconds, windows):
    return {"id": "s", "duration": 100.0, "window_seconds": window_seconds, "windows": windows, "generate_s": 2.0}


def _win(index, offset, raw, truncated=False):
    return {"index": index, "offset": offset, "length": 90.0, "raw": raw, "generated_tokens": 10, "truncated": truncated}


def test_convert_row_full_and_windowed():
    full = convert_row(_raw_row(0, [_win(0, 0.0, RAW)]))
    assert json.loads(full["raw_response"])[0]["Speaker"] == "S01"
    assert full["truncated"] is False and full["moss_truncated"] is False and full["n_speakers"] == 2
    win = convert_row(_raw_row(90, [_win(0, 0.0, RAW), _win(1, 90.0, RAW, truncated=True)]))
    rows = json.loads(win["raw_response"])
    assert {r["Speaker"] for r in rows} == {"w000_S01", "w000_S02", "w001_S01", "w001_S02"}
    assert rows[3]["Start"] == 90.12 and win["moss_truncated"] is True and win["n_windows"] == 2


def test_subtract_intervals():
    assert subtract([(0.0, 10.0)], [(2.0, 3.0), (5.0, 12.0)]) == [(0.0, 2.0), (3.0, 5.0)]
    assert subtract([(0.0, 1.0)], [(0.0, 1.0)]) == []


def test_constrained_ahc_respects_cannot_link_and_threshold():
    e = np.array([[1, 0], [0, 1], [1, 0.05], [0.05, 1]], dtype=float)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    sim = e @ e.T
    # windows: items 0,1 in window 0; items 2,3 in window 1
    assert constrained_ahc(sim, [0, 0, 1, 1], 0.4) == [0, 1, 0, 1]
    # same-window speakers never merge even when identical
    assert constrained_ahc(np.ones((2, 2)), [0, 0], 0.0) == [0, 1]
    # threshold above every cross similarity keeps singletons
    assert constrained_ahc(sim, [0, 0, 1, 1], 1.01) == [0, 1, 2, 3]


def test_vendored_parser_matches_official():
    official = pytest.importorskip("moss_transcribe_diarize.transcript_parser")
    from vibevoice_asr.moss import transcript_parser as vendored

    for text in [RAW, RAW + "[4.0][S02] cut", "[1.0][S01]a [x] b[2.0][2.5][S03]c[2.4]", "junk[1.0][S01]a[2.0]"]:
        assert official.parse_transcript(text) == vendored.parse_transcript(text) or [
            (s.start, s.end, s.speaker, s.text) for s in official.parse_transcript(text)
        ] == [(s.start, s.end, s.speaker, s.text) for s in vendored.parse_transcript(text)]


def test_lift_meeteval_speaker_guards_keeps_results():
    meeteval = pytest.importorskip("meeteval")
    from meeteval.io import SegLST
    from meeteval.wer import cpwer, greedy_orcwer

    ref = SegLST([{"session_id": "s", "speaker": "A", "start_time": 0, "end_time": 1, "words": "a b c"},
                  {"session_id": "s", "speaker": "B", "start_time": 1, "end_time": 2, "words": "d e"}])
    hyp_small = SegLST([{"session_id": "s", "speaker": "x", "start_time": 0, "end_time": 1, "words": "a b"},
                        {"session_id": "s", "speaker": "y", "start_time": 1, "end_time": 2, "words": "d e f"}])
    before = (cpwer(ref, hyp_small)["s"].errors, greedy_orcwer(ref, hyp_small)["s"].errors)
    hyp_many = SegLST([{"session_id": "s", "speaker": f"w{i}", "start_time": i, "end_time": i + 1, "words": "a"} for i in range(25)])
    with pytest.raises(RuntimeError):
        greedy_orcwer(ref, hyp_many)
    meeting_eval.lift_meeteval_speaker_guards()
    assert (cpwer(ref, hyp_small)["s"].errors, greedy_orcwer(ref, hyp_small)["s"].errors) == before
    assert greedy_orcwer(ref, hyp_many)["s"].errors >= 0
    # A "a b c" vs one "a": 2 del; B "d e" vs one "a": 1 sub + 1 del; 23 unmatched streams: 23 ins
    assert cpwer(ref, hyp_many)["s"].errors == 27


def test_lift_meeteval_handles_more_than_52_unmatched_speakers():
    pytest.importorskip("meeteval")
    from meeteval.io import SegLST
    from meeteval.wer import cpwer, tcpwer

    meeting_eval.lift_meeteval_speaker_guards()
    ref = SegLST([{"session_id": "s", "speaker": "A", "start_time": 0, "end_time": 1, "words": "a"}])
    hyp = SegLST([{"session_id": "s", "speaker": f"w{i}", "start_time": i, "end_time": i + 0.5, "words": "a"} for i in range(80)])
    assert cpwer(ref, hyp)["s"].errors == 79
    assert tcpwer(ref, hyp, collar=5)["s"].errors == 79
